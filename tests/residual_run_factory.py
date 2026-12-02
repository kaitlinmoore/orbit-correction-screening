"""A small synthetic residual run on disk, laid out as ``generation.run_generation`` writes one.

Used by the loader, baseline and evaluation tests. Everything is synthetic: NORAD IDs
picked by their seeded role draw (``splits.object_roles``) so that each window gets the
label the test wants under the repo's current split rule, made-up elements and space
weather, and targets with a known form (``T = rate * dt``, small R and N). No real
element set, residual or held-out row is involved.

Files written (the same names and fields the loader reads): ``run_plan.json`` (pinning
the config hashes it is given), ``run_manifest.json`` (plan hash, chunk count, label
check), and per chunk ``chunk_NNNNN.parquet`` (``RESIDUAL_SCHEMA``), ``.log.jsonl`` and
``.done.json`` (plan hash and both files' SHA-256).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orbit_correction import residuals as R
from orbit_correction import splits as S
from orbit_correction import types as T
from orbit_correction.frames import utc_to_tt_seconds

REPO = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO / "config"
LAST_OBSERVED = "2026-11-22"
HISTORY_END = "2026-01-01T00:00:00"
GRID = np.array([60.0, 600.0, 3600.0, 21600.0, 86400.0, 259200.0, 604800.0])

#: Start dates by label: train and dev well clear of blocks, events and the cutoff;
#: dev_time inside the 2019 Q3 block (2019-07-01 to 2019-10-01), and the 2022 Q1 one.
START_UTC = {"train": ["2017-05-01T00:00:00", "2018-03-10T06:00:00", "2023-01-15T00:00:00"],
             "dev": ["2017-05-02T00:00:00", "2018-03-11T06:00:00"],
             "dev_time": ["2019-08-01T00:00:00", "2022-02-01T00:00:00"]}

#: (mean motion rev/day, eccentricity, B*): perigees in several altitude bands.
ORBITS = [(15.6, 0.001, 0.002), (15.1, 0.002, 0.0005), (14.4, 0.004, 0.0001),
          (13.4, 0.03, 0.00005), (12.6, 0.01, 0.00002)]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def ids_with_role(role: str, n: int, cfg: S.SplitConfig, start: int = 20000) -> list[int]:
    """The first ``n`` NORAD IDs from ``start`` whose seeded role is ``role``."""
    out, k = [], start
    while len(out) < n:
        if k not in cfg.forced_heldout_norad_ids and S.object_roles([k], cfg)[k] == role:
            out.append(k)
        k += 1
    return out


@dataclass
class SyntheticRun:
    """The written run and what was put in it, for assertions."""

    run_dir: Path
    windows: list[dict] = field(default_factory=list)
    rates_km_s: dict[int, float] = field(default_factory=dict)


def write_run(run_dir: Path, *, n_train: int = 12, n_dev: int = 6, n_dev_time: int = 6,
              chunk_windows: int = 8, config_dir: Path = CONFIG_DIR, label: str = "baseline",
              relabel: dict[int, str] | None = None, misfit_windows: tuple[int, ...] = (),
              pin: dict[str, str] | None = None, seed: int = 0) -> SyntheticRun:
    """Write a synthetic run; see the module docstring.

    Args:
        run_dir: where to write (created).
        n_train, n_dev, n_dev_time: windows per label (one object each).
        chunk_windows: windows per chunk.
        config_dir: configs whose hashes the plan pins.
        label: the run label in the plan.
        relabel: window index -> label written in place of the true one (to test
            refusals). The log record carries the same label.
        misfit_windows: window indices whose log carries the misfit flag.
        pin: config name -> hash written in the plan instead of the file's.
        seed: target noise.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = S.load_split_config(config_dir / "splits.toml")
    rcfg = R.load_residual_config(config_dir / "residuals.toml")
    rng = np.random.default_rng(seed)
    want = ["train"] * n_train + ["dev"] * n_dev + ["dev_time"] * n_dev_time
    pools = {"train": ids_with_role("train", n_train, cfg),
             "dev": ids_with_role("dev", n_dev + n_dev_time, cfg)}
    dev_ids = iter(pools["dev"])
    train_ids = iter(pools["train"])
    run = SyntheticRun(run_dir)
    for i, lab in enumerate(want):
        nid = next(train_ids) if lab == "train" else next(dev_ids)
        starts = START_UTC[lab]
        start_tt = float(utc_to_tt_seconds(starts[i % len(starts)])) + 37.0 * i
        n, e, bstar = ORBITS[i % len(ORBITS)]
        stored = (relabel or {}).get(i, lab)
        run.windows.append({"window_index": i, "norad_id": nid, "start_tt": start_tt,
                            "label": lab, "stored": stored, "n": n, "e": e, "bstar": bstar,
                            "f81": 70.0 + 13.0 * i, "misfit": i in misfit_windows})
    got = S.assign_split_labels(np.array([w["norad_id"] for w in run.windows]),
                                np.array([w["start_tt"] for w in run.windows]), cfg,
                                last_observed_date_utc=LAST_OBSERVED)
    assert got.tolist() == want, "factory windows don't get the labels they were made for"

    plan = {"run_id": run_dir.name, "label": label, "chunk_windows": chunk_windows,
            "n_windows": len(want), "horizons": int(GRID.size),
            "configs_sha256": {"splits.toml": _sha(config_dir / "splits.toml"),
                               "residuals.toml": _sha(config_dir / "residuals.toml"),
                               **(pin or {})},
            "code": {"commit": "0" * 40, "dirty": False}}
    (run_dir / "run_plan.json").write_text(json.dumps(plan, indent=1))
    plan_sha = _json_sha(plan)

    chunks = [run.windows[k:k + chunk_windows] for k in range(0, len(want), chunk_windows)]
    for c, wins in enumerate(chunks):
        cols: dict[str, list] = {f.name: [] for f in T.RESIDUAL_SCHEMA}
        logs = []
        for w in wins:
            a = np.cbrt(398600.8 / (w["n"] * 2 * np.pi / 86400.0) ** 2)
            perigee = a * (1 - w["e"]) - 6378.135
            band = R.altitude_band(perigee, rcfg)
            sbin = R.solar_activity_bin(w["f81"], rcfg)
            rate = 1e-5 * (1 + w["window_index"] % 3)  # km/s, known along-track drift
            run.rates_km_s[w["window_index"]] = rate
            for dt in GRID:
                vals = {"norad_id": w["norad_id"], "split": w["stored"],
                        "start_epoch_tt_s": w["start_tt"], "dt_s": float(dt),
                        "elset_epoch_tt_s": w["start_tt"], "mean_motion_rev_per_day": w["n"],
                        "eccentricity": w["e"], "inclination_deg": 50.0 + w["window_index"],
                        "raan_deg": 10.0 * w["window_index"], "arg_perigee_deg": 90.0,
                        "mean_anomaly_deg": 359.0 - w["window_index"],
                        "bstar_per_earth_radii": w["bstar"],
                        "mean_motion_dot": 1e-6 * (w["window_index"] - 5),
                        "asof_f107_obs_sfu": w["f81"] + 5.0,
                        "asof_f107_obs_trailing81_sfu": w["f81"], "asof_ap_daily": 7.0,
                        "asof_ap_3h_last": 4.0, "obs_f107_obs_sfu": None,
                        "obs_f107_obs_ctr81_sfu": None, "obs_ap_daily": None,
                        "altitude_band": band, "solar_activity_bin": sbin,
                        "target_r_km": float(1e-3 * rng.standard_normal()),
                        "target_t_km": float(rate * dt),
                        "target_n_km": float(1e-3 * rng.standard_normal())}
                for k, v in vals.items():
                    cols[k].append(v)
            logs.append({"window_index": w["window_index"], "norad_id": w["norad_id"],
                         "epoch_tt_s": w["start_tt"], "split": w["stored"], "status": "ok",
                         "altitude_band": band, "solar_activity_bin": sbin,
                         "eccentricity_bin": R.bin_label(w["e"], (0.001, 0.005, 0.02)),
                         "flags": ["fit_rms_above_threshold"] if w["misfit"] else []})
        table = pa.Table.from_pydict(cols, schema=T.RESIDUAL_SCHEMA)
        T.validate_residual_table(table)
        pq_path = run_dir / f"chunk_{c:05d}.parquet"
        log_path = run_dir / f"chunk_{c:05d}.log.jsonl"
        pq.write_table(table, pq_path)
        log_path.write_text("".join(json.dumps(r) + "\n" for r in logs))
        marker = {"chunk": c, "run_id": run_dir.name, "plan_sha256": plan_sha,
                  "parquet_sha256": _sha(pq_path), "log_sha256": _sha(log_path)}
        (run_dir / f"chunk_{c:05d}.done.json").write_text(json.dumps(marker))
    manifest = {"plan": plan, "plan_sha256": plan_sha, "n_chunks": len(chunks),
                "label_check": {"n_windows": len(want), "n_differ": 0,
                                "last_observed_date_utc": LAST_OBSERVED,
                                "history_end_utc": HISTORY_END}}
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    return run
