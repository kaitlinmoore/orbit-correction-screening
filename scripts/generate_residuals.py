"""Generate residual rows for a window sample: chunked, resumable, every window logged.

    uv run --group datagen python scripts/generate_residuals.py \\
        --windows data/derived/windows/first_batch_v5/windows.parquet \\
        --space-weather data/raw/celestrak/SW-All.txt \\
        --out-root data/derived/residuals --run-id <run-id>

    # the labeled daily-Ap sensitivity run on the subsample:
    uv run --group datagen python scripts/generate_residuals.py \\
        --windows data/derived/windows/first_batch_v5/windows_dailyap.parquet --daily-ap \\
        --space-weather data/raw/celestrak/SW-All.txt \\
        --out-root data/derived/residuals --run-id <run-id>_dailyap

What runs where: SGP4 (the window grid, the epoch state and, under the fitted start
rule, the SGP4 samples over the fit span before the epoch), the rows and the files in
this process (no JVM); truth in
``--workers`` spawned processes, one JVM each, kept for the whole run
(:class:`orbit_correction.generation.TruthWorkerPool`). The training process never
runs this: generation is its own process.

Outputs in ``<out-root>/<run-id>/``: one zstd Parquet file of rows per chunk, one
JSON-lines log per chunk (one record per window: IDs, epoch, split, object type,
strata, status and causes, timings, the area-to-mass rule, the A/m truth flew and its
calibration record, flags, chunk file), a marker per finished chunk, ``run_plan.json`` and
``run_manifest.json`` (code commit, config hashes, orekit-data commit, the
space-weather copy's hash and range, last observed day, seed, counts by status, band
and solar bin). Rerunning the same command skips chunks already written and verified.

Resume guard (2026-11-28). The run plan pins the window table's whole content, the
horizon values, the residual and truth settings, the code (commit, uncommitted changes
and untracked files under ``src/``, ``scripts/`` and ``config/``), the hashes of every
config, the space-weather source and its Orekit copy, the windows file and its
manifest, and the pool manifest; a rerun with any of them changed is refused. Before
anything runs, the windows file must be one its ``windows_manifest.json`` records,
the pool manifest (``--pool-manifest``, default: the path the windows manifest
records) must hash to what the windows manifest records, and the pool's
``catalog_filters.toml`` and ``splits.toml`` must be the repo's current ones. The
space-weather copy is written once: a rerun builds it again to a temporary file and
keeps the existing copy if the bytes are the same (refusing if they differ).

Further refusals (2026-11-28), all before the run directory is made: the script must
live in the same checkout as the ``orbit_correction`` package it imports; git must
answer for that checkout, with no tracked file flagged skip-worktree or
assume-unchanged (:func:`orbit_correction.generation.code_provenance`); and every
window's stored split label must be the one the current split code gives it, with the
pool's own last observed day and history end
(:func:`orbit_correction.generation.check_window_labels`). The plan also pins the
software environment (Python, package versions, the Orekit stack, the
Earth-orientation table) and the parsed space-weather values.

``--daily-ap`` runs truth with NRLMSISE-00 switch 9 = +1 (daily Ap) instead of the
configured -1 (3-hour ap array), labels every output ``dailyap`` and leaves
``config/truth.toml`` unchanged. A worker that dies breaks the pool: the chunk is
retried on a fresh pool (up to three attempts) and the crash is counted in the
manifest. ``--truth-config`` takes another truth configuration
(for example a variant start rule, or ``config/truth_variants/drag_bstar.toml``, the
B* area-to-mass rule that runs before 2026-11-29 used); its hash, start rule and
area-to-mass rule go into the manifest.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

from orbit_correction import generation, residuals, truth_prop
from orbit_correction.frames import tt_seconds_to_utc_isot
from orbit_correction.spaceweather import parse_spaceweather
from orbit_correction.splits import load_split_config

REPO = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--windows", type=Path, required=True, help="windows.parquet from sampling")
    p.add_argument("--space-weather", type=Path, required=True, help="CelesTrak SW-All.txt")
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--daily-ap", action="store_true",
                   help="labeled sensitivity run: NRLMSISE-00 switch 9 = +1 (daily Ap)")
    p.add_argument("--label", default=None, help="output label (default baseline / dailyap)")
    p.add_argument("--truth-config", type=Path, default=truth_prop.CONFIG_PATH)
    p.add_argument("--config", type=Path, default=generation.CONFIG_PATH)
    p.add_argument("--residual-config", type=Path, default=residuals.CONFIG_PATH)
    p.add_argument("--workers", type=int, default=None, help="default: config n_workers")
    p.add_argument("--chunk-windows", type=int, default=None, help="default: config value")
    p.add_argument("--limit", type=int, default=None, help="first N windows only (smoke test)")
    p.add_argument("--include-observed", action="store_true", help="fill the obs_* columns")
    p.add_argument("--pool-manifest", type=Path, default=None,
                   help="pool_manifest.json the windows came from (default: the path the "
                        "windows manifest records)")
    args = p.parse_args(argv)

    # the code must be pinnable, and the script must be part of what is pinned
    generation.check_same_checkout(REPO)
    generation.code_provenance(REPO)

    gcfg = generation.load_generation_config(args.config)
    rcfg = residuals.load_residual_config(args.residual_config)
    tcfg = truth_prop.load_truth_config(args.truth_config)
    if args.daily_ap:
        tcfg = dataclasses.replace(tcfg, msis_ap_switch=1)
    label = args.label or ("dailyap" if args.daily_ap else "baseline")
    workers = args.workers or gcfg.n_workers
    chunk = args.chunk_windows or gcfg.chunk_windows

    # the windows file, its manifest and the pool it was drawn from must agree
    wm = args.windows.parent / "windows_manifest.json"
    if not wm.exists():
        raise SystemExit(f"{wm} not found: the windows file needs its sampling manifest")
    wman = json.loads(wm.read_text())
    windows_sha = generation.file_sha256(args.windows)
    if windows_sha not in (wman.get("windows_sha256"), wman.get("dailyap_sha256")):
        raise SystemExit(f"{args.windows}: its hash is not one {wm.name} records")
    pool_manifest = args.pool_manifest or (
        Path(wman["pool_manifest_path"]) if wman.get("pool_manifest_path") else None)
    if pool_manifest is None:
        raise SystemExit(f"{wm.name} records no pool path: pass --pool-manifest")
    pool_sha = generation.file_sha256(pool_manifest)
    if pool_sha != wman.get("pool_manifest_sha256"):
        raise SystemExit(f"{pool_manifest}: hash {pool_sha[:12]} is not the pool the windows "
                         f"were drawn from ({str(wman.get('pool_manifest_sha256'))[:12]})")
    pman = json.loads(pool_manifest.read_text())
    configs = {
        "truth.toml (as given)": generation.file_sha256(args.truth_config),
        "residuals.toml": generation.file_sha256(args.residual_config),
        "generation.toml": generation.file_sha256(args.config),
        "catalog_filters.toml": generation.file_sha256(REPO / "config" / "catalog_filters.toml"),
        "splits.toml": generation.file_sha256(REPO / "config" / "splits.toml"),
    }
    for name in ("catalog_filters.toml", "splits.toml"):
        if pman["configs_sha256"][name] != configs[name]:
            raise SystemExit(f"config/{name} differs from the one the pool was built with")

    windows = pq.read_table(args.windows)
    roles = set(windows.column("split").to_pylist())
    if not roles <= set(gcfg.roles):
        raise SystemExit(f"windows carry split labels {sorted(roles)}; only {gcfg.roles} allowed")
    # relabel every window (before --limit) with the current split code and the pool's
    # own last observed day and history end; any difference is refused
    psplit = pman.get("split", {})
    if not psplit.get("last_fully_observed_date_utc") or "history_end_utc" not in psplit:
        raise SystemExit(f"{pool_manifest} records no last observed day or history end")
    label_check = generation.check_window_labels(
        windows, load_split_config(REPO / "config" / "splits.toml"),
        psplit["last_fully_observed_date_utc"], psplit["history_end_utc"])
    if args.limit is not None:
        windows = windows.slice(0, args.limit)
    dt_s = residuals.horizon_grid(rcfg)
    sw = parse_spaceweather(args.space_weather)
    epochs = windows.column("epoch_tt_s").to_numpy()
    # under the fitted start, truth also integrates over [epoch - fit span, epoch]
    lead = tcfg.fit_span_s if tcfg.start_rule == truth_prop.FIT_START_RULE else 0.0
    first, last = float(epochs.min() - lead), float(epochs.max() + dt_s[-1])

    run_dir = args.out_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    d0, d1 = str(tt_seconds_to_utc_isot(first))[:10], str(tt_seconds_to_utc_isot(last))[:10]
    copy = space_weather_copy(args.space_weather, run_dir / f"sw_orekit_{d0}_{d1}.txt",
                              first, last)
    strata = generation.window_strata(windows, sw, rcfg, gcfg)

    inputs = {
        "windows_file": str(args.windows.resolve()),
        "windows_sha256": windows_sha,
        "windows_manifest_sha256": generation.file_sha256(wm),
        "pool_manifest": str(pool_manifest.resolve()),
        "pool_manifest_sha256": pool_sha,
        "limit": args.limit,
        "space_weather_source_sha256": generation.file_sha256(args.space_weather),
    }
    plan_extra = {"inputs": inputs, "configs_sha256": configs,
                  "space_weather_copy_sha256": copy.sha256}
    extra = {
        "label": label,
        "command": sys.argv,
        "inputs": inputs,
        "sampling_seed": wman.get("seed"),
        "configs_sha256": configs,
        "pool_configs_sha256": pman["configs_sha256"],
        "label_check": label_check,
        "truth": {
            "config_path": str(args.truth_config.resolve()),
            "settings": dataclasses.asdict(tcfg),
            "start_rule": tcfg.start_rule,
            "fit_span_s": tcfg.fit_span_s if lead else None,
            "msis_ap_switch": tcfg.msis_ap_switch,
            "overridden_at_run_time": {"msis_ap_switch": 1} if args.daily_ap else {},
            "orekit_data_commit": tcfg.orekit_data_commit,
            "orekit_stack": truth_prop.orekit_provenance(),
        },
        "space_weather_copy": {
            "path": copy.path, "sha256": copy.sha256,
            "range_utc": [copy.window_first_utc, copy.window_last_utc],
            "last_fully_observed_utc": copy.last_fully_observed_utc,
            "margin_days": copy.margin_days, "n_filled": copy.n_filled,
        },
        "horizons": {"n": int(dt_s.size), "first_s": float(dt_s[0]), "last_s": float(dt_s[-1])},
    }
    settings = generation.RunSettings(run_id=args.run_id, label=label, chunk_windows=chunk,
                                      n_workers=workers, include_observed=args.include_observed,
                                      fit_rms_flag_m=gcfg.fit_rms_flag_m,
                                      area_flags=gcfg.area_flags)
    start = time.perf_counter()

    def progress(m):
        el = time.perf_counter() - start
        print(f"chunk {m['chunk']:05d}: {m['n_windows']} windows, {m['n_ok']} ok, "
              f"{m['n_rows']} rows, {m['wall_s']:.1f} s ({el:.0f} s so far)", flush=True)

    with generation.TruthWorkerPool(tcfg, copy, workers) as pool:
        man = generation.run_generation(
            windows, run_dir, settings, dt_s=dt_s, residual_cfg=rcfg, space_weather=sw,
            strata=strata, truth_runner=pool.run, truth_cfg=tcfg,
            restart_runner=pool.restart, manifest_extra=extra, plan_extra=plan_extra,
            progress=progress)
    wall = time.perf_counter() - start
    new = len(man["chunks_written_this_call"])
    # the call's wall time (worker start-up included) goes into the manifest too
    man["last_call"] = {"wall_s": wall, "chunks_written": new, "workers": workers,
                        "windows_per_s": None}
    if new == man["n_chunks"] and man["n_windows"]:
        man["last_call"]["windows_per_s"] = man["n_windows"] / wall
    (run_dir / "run_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"status": man["status"], "n_rows": man["n_rows"],
                      "parquet_bytes": man["parquet_bytes"], "chunks_new": new,
                      "wall_s_this_call": round(wall, 1)}, indent=1))
    if new == man["n_chunks"] and man["n_windows"]:
        print(f"throughput this call: {man['n_windows'] / wall:.3f} windows/s "
              f"with {workers} workers")
    return 0


def space_weather_copy(source: Path, path: Path, first: float, last: float):
    """The run's Orekit space-weather copy, written once.

    Writes the copy to a temporary file with :func:`truth_prop.write_space_weather_copy`
    (which checks the range and the data-end margin). If ``path`` doesn't exist, the
    temporary file becomes it. If it exists with the same bytes it is kept untouched
    (the temporary file is removed), so a resumed run reads the very file the earlier
    calls read. If it exists with other bytes, the run is refused.
    """
    tmp = path.with_name(f".{path.name}.new")
    copy = truth_prop.write_space_weather_copy(source, tmp, first, last)
    if path.exists():
        same = generation.file_sha256(path) == copy.sha256
        tmp.unlink()
        if not same:
            raise SystemExit(f"{path} exists with other content than this run's copy")
    else:
        tmp.replace(path)
    return dataclasses.replace(copy, path=str(path.resolve()))


if __name__ == "__main__":
    sys.exit(main())
