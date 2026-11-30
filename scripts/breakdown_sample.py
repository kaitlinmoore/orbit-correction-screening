"""Draw the stratified train-role window sample for the SGP4-minus-truth breakdown.

    uv run python scripts/breakdown_sample.py \\
        --windows data/derived/windows/first_batch_v5/windows.parquet \\
        --baseline-run data/derived/residuals/first_batch_v5 \\
        --out data/derived/breakdown/windows --n 600

The breakdown (``scripts/breakdown_analysis.py``) reruns truth on a few hundred windows
under variant truth configurations (``config/truth_variants/``) and splits SGP4's error
into parts. This script picks those windows from a generated sample:

* **Train role only.** Windows whose split label is ``train`` in both the windows
  file and the baseline run's log. No dev, dev_time, test or reserved window is read
  beyond its label, and none is drawn.
* **Kept windows only.** Windows the baseline run kept (status ``ok``), so every drawn
  window has baseline rows to split. The windows the baseline dropped (re-entry, the
  SGP4 floor, failed fits: about 0.2% of the first batch, nearly all at 250-400 km)
  have no residual to break down.
* **Stratified** by altitude band x solar-activity bin x eccentricity bin, the labels
  the baseline log carries (the generation run's own strata). The ``n`` windows are
  spread as evenly as the cells allow (:func:`allocate`).
* **Seeded and independent of the rest of the sample.** Within a cell, windows are
  taken in the order of a seeded hash of their identity, ``(NORAD ID, start epoch)``
  (salt ``breakdown``; the same key as the daily-Ap draw), skipping an object already
  drawn in another cell, so the sample spreads over objects (:func:`stratified_pick`).

Writes into ``--out``: ``windows.parquet``, the drawn rows of the windows file with
every column unchanged (their own ``window_index`` kept), in draw order, so the first
``k`` rows are a seeded random part of the sample (the baseline reproduction check
runs on them with ``--limit``); and ``windows_manifest.json`` in the layout
``generate_residuals.py`` checks: the windows file's hash, the pool manifest's path
and hash (the same pool as the source sample), the seed, the allocation per cell and
the coverage. Labels and counts only: no residual is read here.

``--bstar0-from <sample dir> --out <dir>`` instead reads a sample this script wrote
(left untouched) and writes the same windows with B* set to 0 (every other column
unchanged) and their own manifest into ``--out``. Run through
``generate_residuals.py`` with a no-drag truth variant, they give the gravity-only
comparison on both sides: SGP4 without its drag term, and a truth start fitted to that
drag-free SGP4. They are analysis inputs only, never training data: their ``B*``
column is not the element set's.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orbit_correction import generation

REPO = Path(__file__).resolve().parents[1]

#: Seed of the breakdown draw (the date it was drawn); recorded in the manifest.
SEED = 20261129
SALT = "breakdown"
STRATA = ("altitude_band", "solar_activity_bin", "eccentricity_bin")


def allocate(cell_sizes: dict, n: int) -> dict:
    """Windows to take from each cell: as equal as the cells allow, ``n`` in all.

    Water-filling: every cell gets the same share, a cell with fewer windows than its
    share gives all it has, and what it can't give is spread over the others. Within
    the equal share, the remainder goes to cells in sorted key order (deterministic).
    If all cells together hold fewer than ``n`` windows, every window is taken.

    Args:
        cell_sizes: windows available per cell (cells with 0 are allowed).
        n: windows wanted.

    Returns:
        ``{cell: count}`` with ``count <= cell_sizes[cell]`` and the counts summing to
        ``min(n, sum(cell_sizes))``.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    out = {c: 0 for c in cell_sizes}
    left = min(n, sum(cell_sizes.values()))
    open_cells = sorted(c for c, s in cell_sizes.items() if s > 0)
    while left > 0 and open_cells:
        share, extra = divmod(left, len(open_cells))
        nxt = []
        for i, c in enumerate(open_cells):
            want = share + (1 if i < extra else 0)
            take = min(want, cell_sizes[c] - out[c])
            out[c] += take
            left -= take
            if out[c] < cell_sizes[c]:
                nxt.append(c)
        if len(nxt) == len(open_cells) and left > 0:
            # every cell took its full share and none is exhausted: cannot happen,
            # since the shares sum to `left`; guard against an endless loop
            raise RuntimeError("allocation did not converge")
        open_cells = nxt
    return out


def stratified_pick(keys: list[str], cells: list, objects: list, n: int, seed: int,
                    salt: str = SALT) -> tuple[np.ndarray, dict]:
    """Indices of the drawn windows, in draw order, and the allocation per cell.

    Each window's draw is ``generation._draws(seed, salt, [key])`` (a seeded hash of
    its identity, independent of the other windows). Cells get :func:`allocate`'s
    counts. Within a cell, windows are taken in increasing draw, skipping a window
    whose object was already drawn (cells are filled in increasing order of their
    smallest draw, round by round, one window per cell per round, so no cell is
    favoured for an object two cells share). If skipping objects leaves a cell short,
    the cell is filled with windows of objects already drawn, again in draw order, so
    the allocation always holds. The result is sorted by draw.

    Args:
        keys: window identities (``generation.dailyap_window_keys``).
        cells: stratum cell of each window (hashable).
        objects: NORAD ID of each window.
        n: windows wanted.
        seed, salt: the draw's seed and salt.
    """
    if not (len(keys) == len(cells) == len(objects)):
        raise ValueError("keys, cells and objects must have the same length")
    d = generation._draws(seed, salt, keys)
    by_cell: dict = {}
    for i in np.argsort(d, kind="stable"):
        by_cell.setdefault(cells[i], []).append(int(i))
    alloc = allocate({c: len(v) for c, v in by_cell.items()}, n)
    chosen: list[int] = []
    taken_obj: set = set()
    got = Counter()
    pos = {c: 0 for c in by_cell}
    order = sorted(by_cell, key=lambda c: d[by_cell[c][0]])
    # rounds: each cell takes its next window of an object not yet drawn
    progress = True
    while progress:
        progress = False
        for c in order:
            if got[c] >= alloc[c]:
                continue
            lst = by_cell[c]
            while pos[c] < len(lst) and objects[lst[pos[c]]] in taken_obj:
                pos[c] += 1
            if pos[c] < len(lst):
                i = lst[pos[c]]
                pos[c] += 1
                chosen.append(i)
                taken_obj.add(objects[i])
                got[c] += 1
                progress = True
    # cells left short by the one-window-per-object rule: fill in draw order
    picked = set(chosen)
    for c in order:
        for i in by_cell[c]:
            if got[c] >= alloc[c]:
                break
            if i not in picked:
                chosen.append(i)
                picked.add(i)
                got[c] += 1
    idx = np.array(sorted(chosen, key=lambda i: d[i]), dtype=np.int64)
    return idx, alloc


def with_bstar_zero(windows: pa.Table) -> pa.Table:
    """The same windows with ``bstar_per_earth_radii`` set to 0; every other column kept.

    SGP4 reads drag only through B* (``sgp4init``; the mean-motion derivatives are not
    used by SGP4 propagation), so this is SGP4 without drag on the same mean elements.
    """
    i = windows.schema.get_field_index("bstar_per_earth_radii")
    field = windows.schema.field(i)
    return windows.set_column(i, field, pa.array(np.zeros(windows.num_rows), type=field.type))


def write_bstar0_copy(windows: pa.Table, manifest: dict, src_dir: Path, out: Path) -> None:
    """Write :func:`with_bstar_zero` of the sample and its manifest into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "windows.parquet"
    pq.write_table(with_bstar_zero(windows), path, compression="zstd")
    m = dict(manifest)
    m.update(
        written_utc=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        code=generation.code_provenance(REPO),
        purpose="SGP4-minus-truth breakdown (exploratory): the stratified sample with B* = 0, "
                "for gravity-only runs on both sides (analysis input, not training data)",
        modified_columns={"bstar_per_earth_radii": 0.0},
        unmodified_sample=str((src_dir / "windows.parquet").resolve()),
        unmodified_sample_sha256=manifest["windows_sha256"],
        unmodified_sample_manifest_sha256=generation.file_sha256(src_dir / "windows_manifest.json"),
        windows_sha256=generation.file_sha256(path),
    )
    (out / "windows_manifest.json").write_text(json.dumps(m, indent=1) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--windows", type=Path,
                   help="windows.parquet the baseline run was generated from")
    p.add_argument("--baseline-run", type=Path,
                   help="the generation run of those windows (its log gives status and strata)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--bstar0-from", type=Path, default=None,
                   help="a sample directory this script wrote: write its B* = 0 copy to --out")
    args = p.parse_args(argv)
    if args.bstar0_from is not None:
        src = args.bstar0_from
        man = json.loads((src / "windows_manifest.json").read_text())
        if generation.file_sha256(src / "windows.parquet") != man["windows_sha256"]:
            raise SystemExit(f"{src}/windows.parquet is not the file its manifest records")
        write_bstar0_copy(pq.read_table(src / "windows.parquet"), man, src, args.out)
        print(f"wrote {args.out / 'windows.parquet'} (B* = 0)")
        return 0
    if args.windows is None or args.baseline_run is None:
        p.error("--windows and --baseline-run are required to draw a sample")

    windows = pq.read_table(args.windows)
    wm = json.loads((args.windows.parent / "windows_manifest.json").read_text())
    man = json.loads((args.baseline_run / "run_manifest.json").read_text())
    if man["plan"]["inputs"]["windows_sha256"] != generation.file_sha256(args.windows):
        raise SystemExit(f"{args.baseline_run} was not generated from {args.windows}")
    log = {(r["norad_id"], r["epoch_tt_s"]): r for r in generation.read_logs(args.baseline_run)}
    keys = generation.dailyap_window_keys(windows)
    ids = windows.column("norad_id").to_pylist()
    t0 = windows.column("epoch_tt_s").to_pylist()
    split = windows.column("split").to_pylist()

    # train-role windows the baseline kept; only their labels are read
    elig = []
    for i, (a, b, s) in enumerate(zip(ids, t0, split, strict=True)):
        r = log[(a, b)]
        if s == "train" and r["split"] == "train" and r["status"] == "ok":
            elig.append(i)
    elig = np.array(elig, dtype=np.int64)
    cells = [tuple(log[(ids[i], t0[i])][k] for k in STRATA) for i in elig]
    pick, alloc = stratified_pick([keys[i] for i in elig], cells, [ids[i] for i in elig],
                                  args.n, args.seed)
    rows = elig[pick]
    out_t = windows.take(pa.array(rows, type=pa.int64()))
    assert set(out_t.column("split").to_pylist()) == {"train"}

    args.out.mkdir(parents=True, exist_ok=True)
    wpath = args.out / "windows.parquet"
    pq.write_table(out_t, wpath, compression="zstd")
    picked_cells = Counter(cells[i] for i in pick)
    manifest = {
        "written_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "code": generation.code_provenance(REPO),
        "purpose": "SGP4-minus-truth breakdown (exploratory): stratified train-role sample",
        "n_windows": out_t.num_rows,
        "n_objects": len(set(out_t.column("norad_id").to_pylist())),
        "seed": args.seed,
        "salt": SALT,
        "rule": "train role, baseline status ok; band x solar bin x eccentricity bin; "
                "equal allocation (water-filling); seeded identity draw within a cell, "
                "one window per object where the cell allows",
        "source_windows_file": str(args.windows.resolve()),
        "source_windows_sha256": generation.file_sha256(args.windows),
        "source_windows_manifest_sha256": generation.file_sha256(
            args.windows.parent / "windows_manifest.json"),
        "baseline_run": str(args.baseline_run.resolve()),
        "baseline_plan_sha256": man.get("plan_sha256"),
        "n_eligible": int(elig.size),
        "cells": {"|".join(c): {"eligible": int(sum(1 for x in cells if x == c)),
                                "allocated": int(alloc[c]), "drawn": int(picked_cells[c])}
                  for c in sorted(alloc)},
        "pool_manifest_path": wm["pool_manifest_path"],
        "pool_manifest_sha256": wm["pool_manifest_sha256"],
        "roles": ["train"],
        "coverage": {k: dict(sorted(Counter(c[j] for c in (cells[i] for i in pick)).items()))
                     for j, k in enumerate(STRATA)},
        "windows_sha256": generation.file_sha256(wpath),
    }
    (args.out / "windows_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("n_windows", "n_objects", "n_eligible",
                                               "coverage")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
