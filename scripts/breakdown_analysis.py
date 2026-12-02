"""Split SGP4's error against truth into gravity and drag parts (exploratory).

    uv run python scripts/breakdown_analysis.py \\
        --sample data/derived/breakdown/windows \\
        --sample-bstar0 data/derived/breakdown/windows_bstar0 \\
        --baseline-run data/derived/residuals/first_batch_v5 \\
        --runs data/derived/breakdown/runs \\
        --out data/derived/breakdown/report

Inputs: the stratified train-role sample (``scripts/breakdown_sample.py``), the
baseline generation run its windows come from (its rows are reused, not regenerated),
and the variant runs of ``generate_residuals.py`` on the sample, one per truth
configuration in ``config/truth_variants/``:

==============================  ==============  ======================  =============
run id                          SGP4            truth                   fitted to
==============================  ==============  ======================  =============
baseline (first batch rows)     with B*         zonals 36 + drag        SGP4 with B*
``baseline_check`` (first 60)   with B*         zonals 36 + drag        SGP4 with B*
``no_drag``                     with B*         zonals 36               SGP4 with B*
``low_order_no_drag``           with B*         zonals J2-J4            SGP4 with B*
``low_order_drag``              with B*         zonals J2-J4 + drag     SGP4 with B*
``no_drag_sgp4_bstar0``         B* = 0          zonals 36               SGP4, B* = 0
``low_order_no_drag_sgp4_bstar0`` B* = 0        zonals J2-J4            SGP4, B* = 0
==============================  ==============  ======================  =============

Every truth here has A/m from B* (the area-to-mass rule ``"bstar"``, truth until
2026-11-29): the first batch was generated with it, the variant files name it, and
``baseline_check`` reproduces with ``--truth-config config/truth_variants/drag_bstar.toml``
(``config/truth.toml`` now calibrates A/m; see ``scripts/dragcal_analysis.py``).

Every residual is SGP4 minus truth in curvilinear RTN, in the frame of the SGP4 state
the run used (``residuals.rtn_from_window``). Write rho(P) for the residual of a point
P against SGP4 *with* B* (S): rho(P) = c(S) - c(P) in S's curvilinear coordinates.
In one frame, differences of residuals telescope exactly, so a split whose parts are
all measured against S adds up to the baseline to rounding. The B* = 0 runs are
measured against S0 (SGP4 without drag); :func:`to_common_frame` rebuilds their truth
positions (``residuals.states_from_rtn``) and measures them against S, so they join
the same telescoping sum.

Two splits (:func:`split_parts`):

* **As specified** (all against S): drag part = baseline - no drag; higher-zonal part
  = no drag - low-order; SGP4 against low-order gravity = the low-order residual. Here
  SGP4 keeps its drag term, so the third part also holds SGP4's own drag displacement
  and the drag the no-drag fit absorbs from SGP4's decay over the fit span.
* **Gravity-only on both sides** (the definition of the earlier gravity-only split:
  B* 0 in SGP4, no drag in truth, truth fitted to that SGP4): SGP4 gravity theory
  against J2-J4 = rho(T4') - rho(S0); higher zonals J5-J36 = rho(T36') - rho(T4');
  drag-model difference = baseline - rho(T36') + rho(S0), which is SGP4's own drag
  displacement rho(S0) minus truth's (baseline - rho(T36')), each with what its fitted
  start does with drag. Primes mark truths fitted to S0.

Checks (:func:`split_parts`): both closures (the parts minus the baseline); the frame
effect (the gravity-theory part measured against S, minus the same difference
measured against S0 as its run wrote it); the interaction (the truth drag effect under
degree-36 zonals minus the same under J2-J4: does the drag part depend on the gravity
field?); the fit absorption (the J2-J4 no-drag truth fitted to S minus the same fitted
to S0); and the higher-zonal part's dependence on the fit.

Also: the baseline reproduction check, the offset at the first horizon (60 s) under
every run (the cross-track offset at 250-400 km), and the fitted start's misfit
against the drag part.

**Train role only.** The sample and every run carry ``train`` rows only, and the
loader refuses anything else. Writes ``breakdown.json``, ``breakdown.md`` and
``parts.parquet`` (one row per window and horizon: keys, strata, and each part's R, T
and N) into ``--out``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from orbit_correction import cheap_prop, generation, residuals

ALLOWED = {"train"}
HORIZONS = {"1 h": 3600.0, "1 d": 86400.0, "3 d": 259200.0, "7 d": 604800.0}
TARGETS = ("target_r_km", "target_t_km", "target_n_km")
COMPONENTS = ("R", "T", "N")
KEY = ("norad_id", "start_epoch_tt_s", "dt_s")
GROUPINGS = ("altitude_band", "solar_activity_bin", "eccentricity_bin")

#: Variant runs in ``--runs`` (directory name -> short name used below).
VARIANT_RUNS = {
    "no_drag": "ND",
    "low_order_no_drag": "LO",
    "low_order_drag": "LOD",
    "no_drag_sgp4_bstar0": "ND0",
    "low_order_no_drag_sgp4_bstar0": "LO0",
}

#: The two splits, in the order their parts are reported.
SPLIT_AS_SPECIFIED = ("drag_part", "higher_zonal_part", "sgp4_vs_low_order")
SPLIT_GRAVITY_ONLY = ("sgp4_gravity_vs_j2j4", "higher_zonals", "drag_model_difference")
SUBPARTS = ("sgp4_own_drag", "truth_drag")
EXTRA = ("sgp4_gravity_vs_zonal36", "sgp4_bstar0_vs_truth")
CHECKS = ("closure_as_specified", "closure_gravity_only", "frame_effect", "interaction",
          "fit_absorption_j2j4", "zonal_fit_dependence")
LABELS = {
    "baseline": "baseline (SGP4 - truth)",
    "drag_part": "drag part (baseline - no drag)",
    "higher_zonal_part": "higher-zonal part (no drag - low-order)",
    "sgp4_vs_low_order": "SGP4 vs low-order gravity (low-order residual)",
    "sgp4_gravity_vs_j2j4": "SGP4 gravity theory vs J2-J4",
    "higher_zonals": "higher zonals J5-J36",
    "drag_model_difference": "drag-model difference",
    "sgp4_own_drag": "SGP4's own drag displacement",
    "truth_drag": "truth's drag effect (sign: residual)",
    "sgp4_gravity_vs_zonal36": "SGP4 gravity theory vs zonals to 36",
    "sgp4_bstar0_vs_truth": "SGP4 with B* = 0 vs truth",
    "closure_as_specified": "closure, as specified",
    "closure_gravity_only": "closure, gravity-only split",
    "frame_effect": "frame effect (gravity part against S minus against S0)",
    "interaction": "interaction (drag effect under 36 minus under J2-J4)",
    "fit_absorption_j2j4": "fit absorption (J2-J4 truth fitted to S minus to S0)",
    "zonal_fit_dependence": "higher-zonal part, fitted to S minus to S0",
}


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def load_rows(run_dir: Path, windows: set[tuple[int, float]] | None = None) -> pa.Table:
    """One run's rows, sorted by (NORAD ID, start epoch, dt), for the given windows only.

    Refuses rows with any split label other than ``train``. ``windows`` restricts a
    large run (the first batch) to the sample's windows; the variant runs hold only
    the sample.
    """
    cols = [*KEY, "split", "altitude_band", "solar_activity_bin", *TARGETS]
    ids = None if windows is None else pa.array(sorted({w[0] for w in windows}), pa.int64())
    parts = []
    for f in sorted(run_dir.glob("chunk_*.parquet")):
        t = pq.read_table(f, columns=cols)
        if ids is not None:
            t = t.filter(pc.is_in(t.column("norad_id"), value_set=ids))
        parts.append(t)
    t = pa.concat_tables(parts)
    if windows is not None:
        keep = [(a, b) in windows for a, b in zip(t.column("norad_id").to_pylist(),
                                                   t.column("start_epoch_tt_s").to_pylist(),
                                                   strict=True)]
        t = t.filter(pa.array(keep))
    labels = set(t.column("split").unique().to_pylist())
    if not labels <= ALLOWED:
        raise SystemExit(f"{run_dir}: rows carry split labels {sorted(labels)}; train only")
    return t.take(pc.sort_indices(t, [(k, "ascending") for k in KEY]))


def load_log(run_dir: Path, windows: set[tuple[int, float]] | None = None) -> dict:
    """A run's log records keyed by (NORAD ID, start epoch), refusing non-train records
    among the windows kept."""
    out = {}
    for r in generation.read_logs(run_dir):
        k = (r["norad_id"], r["epoch_tt_s"])
        if windows is not None and k not in windows:
            continue
        if r["split"] not in ALLOWED:
            raise SystemExit(f"{run_dir}: log record with split {r['split']!r}; train only")
        out[k] = r
    return out


def rtn(t: pa.Table) -> np.ndarray:
    """The (R, T, N) targets of a row table, shape (n, 3), km."""
    return np.column_stack([t.column(c).to_numpy() for c in TARGETS])


def keys_of(t: pa.Table) -> list[tuple]:
    return list(zip(*(t.column(k).to_pylist() for k in KEY), strict=True))


def check_aligned(ref: pa.Table, other: pa.Table, name: str) -> None:
    """Both tables hold the same (window, horizon) keys in the same order, or refuse."""
    if keys_of(ref) != keys_of(other):
        raise SystemExit(f"{name}: rows don't match the baseline's windows and horizons "
                         "(a window kept in one run and dropped in another?)")


# --------------------------------------------------------------------------------------
# Frames and the split
# --------------------------------------------------------------------------------------


def to_common_frame(r_s, v_s, r_s0, v_s0, rtn_s0) -> np.ndarray:
    """A residual measured against S0, measured against S instead (one window).

    ``rtn_s0`` is (R, T, N) of a truth position P against the S0 states (``r_s0``,
    ``v_s0``), as its run wrote it. P is rebuilt with ``residuals.states_from_rtn``
    (the exact inverse) and measured against the S states with
    ``residuals.rtn_from_window`` (the row builder's path, angle unwrapped from the
    first horizon). All arrays (n, 3), one window, in time order.
    """
    p = residuals.states_from_rtn(r_s0, v_s0, rtn_s0)
    return residuals.rtn_from_window(r_s, v_s, p)


def split_parts(b, nd, lo, lod, rho_s0, rho_t36p, rho_t4p, lo0) -> dict[str, np.ndarray]:
    """Both splits, their sub-parts and the checks, from residual arrays (n, 3) each.

    Args:
        b: baseline residual, S - T (zonals 36 + drag, fitted to S).
        nd, lo, lod: no-drag, J2-J4 no-drag and J2-J4 with drag truths, fitted to S.
        rho_s0: SGP4 without drag measured against S (S - S0: SGP4's own drag).
        rho_t36p, rho_t4p: the no-drag truths fitted to S0 (zonals 36, J2-J4),
            measured against S (:func:`to_common_frame`).
        lo0: the J2-J4 no-drag truth fitted to S0, measured against S0 (its run's own
            residual), for the frame-effect check.

    All against S unless said otherwise; every part is SGP4 minus truth in sign.
    """
    p = {
        # as specified
        "drag_part": b - nd,
        "higher_zonal_part": nd - lo,
        "sgp4_vs_low_order": lo,
        # gravity-only on both sides
        "sgp4_gravity_vs_j2j4": rho_t4p - rho_s0,
        "higher_zonals": rho_t36p - rho_t4p,
        "drag_model_difference": b - rho_t36p + rho_s0,
        "sgp4_own_drag": rho_s0,
        "truth_drag": b - rho_t36p,
        "sgp4_gravity_vs_zonal36": rho_t36p - rho_s0,
        # SGP4 with B* = 0 against the baseline truth (measured against S): what is left
        # if SGP4's drag term is simply dropped
        "sgp4_bstar0_vs_truth": b - rho_s0,
    }
    p["closure_as_specified"] = b - (p["drag_part"] + p["higher_zonal_part"]
                                     + p["sgp4_vs_low_order"])
    p["closure_gravity_only"] = b - (p["sgp4_gravity_vs_j2j4"] + p["higher_zonals"]
                                     + p["drag_model_difference"])
    p["frame_effect"] = p["sgp4_gravity_vs_j2j4"] - lo0
    p["interaction"] = (b - nd) - (lod - lo)
    p["fit_absorption_j2j4"] = lo - rho_t4p
    p["zonal_fit_dependence"] = p["higher_zonal_part"] - p["higher_zonals"]
    return p


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def comp_stats(x: np.ndarray) -> dict:
    """n, median and p95 of |x|, signed median (None when empty)."""
    a = np.abs(x)
    if not x.size:
        return {"n": 0, "med_abs": None, "p95_abs": None, "med_signed": None}
    return {"n": int(x.size), "med_abs": float(np.median(a)),
            "p95_abs": float(np.percentile(a, 95)), "med_signed": float(np.median(x))}


def grouped(parts: dict, names, groups: dict, dt: np.ndarray, hz: dict) -> dict:
    """{grouping: {group: {horizon: {part: {R|T|N|norm: stats}}}}}, plus "all"."""
    out: dict = {}
    allg = {"all": np.full(dt.size, "all")}
    for gname, g in {**allg, **groups}.items():
        out[gname] = {}
        for val in sorted(set(g.tolist())):
            out[gname][val] = {}
            for hname, h in hz.items():
                sel = (g == val) & (dt == h)
                cell = {}
                for name in names:
                    v = parts[name][sel]
                    cell[name] = {c: comp_stats(v[:, j]) for j, c in enumerate(COMPONENTS)}
                    cell[name]["norm"] = comp_stats(np.linalg.norm(v, axis=1))
                out[gname][val][hname] = cell
    return out


def dominance(parts: dict, names, groups: dict, dt: np.ndarray, hz: dict) -> dict:
    """Per group and horizon: share of windows in which each part has the largest
    position difference (3-D norm), and the median cancellation ratio
    |baseline| / sum of |part| (1 = the parts add without cancelling)."""
    norms = {n: np.linalg.norm(parts[n], axis=1) for n in names}
    total = np.linalg.norm(parts["baseline"], axis=1)
    stack = np.column_stack([norms[n] for n in names])
    top = np.argmax(stack, axis=1)
    ssum = stack.sum(axis=1)
    out: dict = {}
    for gname, g in {"all": np.full(dt.size, "all"), **groups}.items():
        out[gname] = {}
        for val in sorted(set(g.tolist())):
            out[gname][val] = {}
            for hname, h in hz.items():
                sel = (g == val) & (dt == h)
                k = int(sel.sum())
                cnt = Counter(top[sel].tolist())
                ratio = np.divide(total[sel], ssum[sel], out=np.ones(k), where=ssum[sel] > 0)
                out[gname][val][hname] = {
                    "n": k,
                    "largest_share": {n: cnt.get(i, 0) / k if k else None
                                      for i, n in enumerate(names)},
                    "cancellation_ratio_median": float(np.median(ratio)) if k else None,
                }
    return out


def spearman(x, y) -> float | None:
    """Spearman rank correlation (scipy), None with fewer than 3 finite pairs."""
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    return float(spearmanr(x[ok], y[ok]).statistic)


def nearest_horizons(dt: np.ndarray) -> dict[str, float]:
    grid = np.unique(dt)
    return {k: float(grid[np.argmin(np.abs(grid - v))]) for k, v in HORIZONS.items()}


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


def fmt(x) -> str:
    if x is None:
        return "-"
    if x == 0:
        return "0"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.3g}"


def md_parts_table(title: str, tab: dict, names, hz, comp: str, signed: bool = True):
    """Rows group x horizon; a column per part: med |.| / p95 |.| (signed median)."""
    head = "| group | horizon | n | " + " | ".join(LABELS.get(n, n) for n in names) + " |"
    lines = [f"#### {title}", "", head, "|---|---|---|" + "---|" * len(names)]
    for g, by_h in tab.items():
        for i, h in enumerate(hz):
            cells = []
            for n in names:
                s = by_h[h][n][comp]
                c = f"{fmt(s['med_abs'])} / {fmt(s['p95_abs'])}"
                if signed and comp != "norm":
                    c += f" ({fmt(s['med_signed'])})"
                cells.append(c)
            n0 = by_h[h][names[0]][comp]["n"]
            lines.append(f"| {g if i == 0 else ''} | {h} | {n0} | " + " | ".join(cells) + " |")
    return lines + [""]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--sample-bstar0", type=Path, required=True)
    p.add_argument("--baseline-run", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    # ---- sample and runs ----
    wman = json.loads((args.sample / "windows_manifest.json").read_text())
    sample = pq.read_table(args.sample / "windows.parquet")
    if generation.file_sha256(args.sample / "windows.parquet") != wman["windows_sha256"]:
        raise SystemExit("the sample's windows file is not the one its manifest records")
    if set(sample.column("split").to_pylist()) != ALLOWED:
        raise SystemExit("the sample holds windows other than train")
    order = np.lexsort((sample.column("epoch_tt_s").to_numpy(),
                        sample.column("norad_id").to_numpy()))
    sample = sample.take(pa.array(order))  # (NORAD ID, epoch) order, as the rows
    s0 = pq.read_table(args.sample_bstar0 / "windows.parquet").take(pa.array(order))
    if (s0.column("norad_id").to_pylist() != sample.column("norad_id").to_pylist()
            or s0.column("epoch_tt_s").to_pylist() != sample.column("epoch_tt_s").to_pylist()
            or np.any(s0.column("bstar_per_earth_radii").to_numpy() != 0.0)):
        raise SystemExit("the B* = 0 sample is not the sample with B* set to 0")
    wins = set(zip(sample.column("norad_id").to_pylist(),
                   sample.column("epoch_tt_s").to_pylist(), strict=True))

    base_t = load_rows(args.baseline_run, wins)
    base_log = load_log(args.baseline_run, wins)
    runs = {short: load_rows(args.runs / rid) for rid, short in VARIANT_RUNS.items()}
    logs = {short: load_log(args.runs / rid) for rid, short in VARIANT_RUNS.items()}
    mans = {rid: json.loads((args.runs / rid / "run_manifest.json").read_text())
            for rid in (*VARIANT_RUNS, "baseline_check")}
    for rid, short in VARIANT_RUNS.items():
        check_aligned(base_t, runs[short], rid)
    if len({(k[0], k[1]) for k in keys_of(base_t)}) != len(wins):
        raise SystemExit("the baseline run lacks rows for some sample windows")

    dt = base_t.column("dt_s").to_numpy()
    grid = np.unique(dt)
    n_h = grid.size
    if dt.size != len(wins) * n_h or not np.array_equal(dt.reshape(-1, n_h)[0], grid):
        raise SystemExit("rows are not one full horizon grid per window")
    hz = nearest_horizons(dt)

    # ---- baseline reproduction (first rows of the sample, regenerated) ----
    bc = load_rows(args.runs / "baseline_check")
    idx = {k: i for i, k in enumerate(keys_of(base_t))}
    ii = np.array([idx[k] for k in keys_of(bc)])
    diff = rtn(bc) - rtn(base_t)[ii]
    repro = {
        "windows": len({(k[0], k[1]) for k in keys_of(bc)}),
        "max_abs_diff_km": dict(zip(COMPONENTS, np.abs(diff).max(axis=0).tolist(),
                                    strict=True)),
        "truth_settings_sha256_equal": mans["baseline_check"]["plan"]["truth_settings_sha256"]
        == json.loads((args.baseline_run / "run_manifest.json").read_text())["plan"][
            "truth_settings_sha256"],
    }

    # ---- SGP4 with and without B* on the grid; gravity-only truths against S ----
    sg = cheap_prop.propagate_sgp4_from_epoch(sample, grid)
    sg0 = cheap_prop.propagate_sgp4_from_epoch(s0, grid)
    if not all(r.status.ok for r in (*sg, *sg0)):
        raise SystemExit("SGP4 did not cover every window on the grid")
    res = {"B": rtn(base_t), **{k: rtn(v) for k, v in runs.items()}}
    rho_s0 = np.empty_like(res["B"])
    rho_t36p = np.empty_like(res["B"])
    rho_t4p = np.empty_like(res["B"])
    rebuild_err = 0.0
    for w, (a, b) in enumerate(zip(sg, sg0, strict=True)):
        sl = slice(w * n_h, (w + 1) * n_h)
        ra, va = a.trajectory.r_gcrf_km, a.trajectory.v_gcrf_km_s
        rb, vb = b.trajectory.r_gcrf_km, b.trajectory.v_gcrf_km_s
        rho_s0[sl] = residuals.rtn_from_window(ra, va, rb)
        rho_t36p[sl] = to_common_frame(ra, va, rb, vb, res["ND0"][sl])
        rho_t4p[sl] = to_common_frame(ra, va, rb, vb, res["LO0"][sl])
        # the rebuilt truth position, measured back against S0, gives the run's rows
        back = residuals.rtn_from_window(rb, vb, residuals.states_from_rtn(rb, vb,
                                                                           res["ND0"][sl]))
        rebuild_err = max(rebuild_err, float(np.abs(back - res["ND0"][sl]).max()))
    parts = split_parts(res["B"], res["ND"], res["LO"], res["LOD"], rho_s0, rho_t36p,
                        rho_t4p, res["LO0"])
    parts["baseline"] = res["B"]

    # strata from the baseline log (the generation run's labels)
    nid = base_t.column("norad_id").to_pylist()
    t0 = base_t.column("start_epoch_tt_s").to_pylist()
    groups = {
        "altitude_band": np.array(base_t.column("altitude_band").to_pylist()),
        "solar_activity_bin": np.array(base_t.column("solar_activity_bin").to_pylist()),
        "eccentricity_bin": np.array([base_log[(a, b)]["eccentricity_bin"]
                                      for a, b in zip(nid, t0, strict=True)]),
    }

    names_all = ("baseline", *SPLIT_AS_SPECIFIED, *SPLIT_GRAVITY_ONLY, *SUBPARTS, *EXTRA,
                 *CHECKS)
    tables = grouped(parts, names_all, groups, dt, hz)
    cross = {"band_x_solar_bin": np.array([f"{a}, {b}" for a, b in zip(
        groups["altitude_band"], groups["solar_activity_bin"], strict=True)])}
    tables_cross = grouped(parts, ("baseline", "drag_model_difference", *SUBPARTS,
                                   "sgp4_bstar0_vs_truth"), cross, dt, hz)["band_x_solar_bin"]
    dom = dominance(parts, SPLIT_GRAVITY_ONLY, groups, dt, hz)
    dom_spec = dominance(parts, SPLIT_AS_SPECIFIED, groups, dt, hz)

    # ---- offset at the first horizon under every run ----
    first = dt == grid[0]
    band = groups["altitude_band"]
    ecc = groups["eccentricity_bin"]
    t0_runs = {"baseline": res["B"], **{k: res[k] for k in runs}}
    t0_off = {}
    for name, r in t0_runs.items():
        t0_off[name] = {}
        for b in sorted(set(band.tolist())):
            sel = first & (band == b)
            t0_off[name][b] = {c: comp_stats(r[sel, j]) for j, c in enumerate(COMPONENTS)}
    t0_low_by_ecc = {}
    for name, r in t0_runs.items():
        t0_low_by_ecc[name] = {}
        for e in sorted(set(ecc.tolist())):
            sel = first & (band == "250-400") & (ecc == e)
            t0_low_by_ecc[name][e] = comp_stats(r[sel, 2])

    # ---- fitted-start misfit against the drag part ----
    win_keys = sorted(wins)
    wband = np.array([base_log[k]["altitude_band"] for k in win_keys])
    misfit = {"baseline": np.array([base_log[k]["fit_rms_m"] for k in win_keys], float)}
    for short, lg in logs.items():
        misfit[short] = np.array([lg[k]["fit_rms_m"] for k in win_keys], float)
    flagged = {name: sum("fit_rms_above_threshold" in (lg[k].get("flags") or [])
                         for k in win_keys)
               for name, lg in {"baseline": base_log, **logs}.items()}
    wpos = {k: i for i, k in enumerate(win_keys)}
    row_w = np.array([wpos[(a, b)] for a, b in zip(nid, t0, strict=True)])
    bstar = np.array([float(x) for x in sample.column("bstar_per_earth_radii").to_pylist()])
    misfit_out = {"by_band": {}, "flagged_windows": flagged, "low_band_spearman": {}}
    for b in sorted(set(wband.tolist())):
        sel = wband == b
        misfit_out["by_band"][b] = {
            name: {"median": float(np.median(m[sel])), "p90": float(np.percentile(m[sel], 90)),
                   "max": float(m[sel].max())} for name, m in misfit.items()}
    low = wband == "250-400"
    for hname in ("1 d", "7 d"):
        at = dt == hz[hname]
        per_w = {}
        for name in ("drag_model_difference", "truth_drag", "sgp4_own_drag", "drag_part",
                     "sgp4_gravity_vs_j2j4"):
            v = np.full(len(win_keys), np.nan)
            v[row_w[at]] = np.abs(parts[name][at, 1])
            per_w[name] = v
        misfit_out["low_band_spearman"][hname] = {
            f"fit_rms_baseline vs |{n} T|": spearman(misfit["baseline"][low], v[low])
            for n, v in per_w.items()}
    misfit_out["low_band_spearman"]["fit_rms_baseline vs B*"] = spearman(
        misfit["baseline"][low], bstar[low])
    misfit_out["low_band_spearman"]["fit_rms_baseline vs fit_rms_ND0"] = spearman(
        misfit["baseline"][low], misfit["ND0"][low])

    report = {
        "sample": {"path": str(args.sample.resolve()), "windows_sha256": wman["windows_sha256"],
                   "n_windows": len(wins), "seed": wman["seed"], "coverage": wman["coverage"]},
        "runs": {rid: {"label": m.get("label"), "status": m["status"],
                       "truth_config": m["truth"]["config_path"],
                       "commit": m["plan"]["code"]["commit"], "dirty": m["plan"]["code"]["dirty"],
                       "plan_sha256": m["plan_sha256"],
                       "windows_file": m["plan"]["inputs"]["windows_file"]}
                 for rid, m in mans.items()},
        "horizons_used_s": hz,
        "reproduction": repro,
        "frame_rebuild_max_abs_km": rebuild_err,
        "tables": tables,
        "tables_band_x_solar_bin": tables_cross,
        "dominance_gravity_only_split": dom,
        "dominance_as_specified": dom_spec,
        "first_horizon_s": float(grid[0]),
        "first_horizon_offset_by_band": t0_off,
        "first_horizon_n_250_400_by_eccentricity": t0_low_by_ecc,
        "fit_misfit": misfit_out,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "breakdown.json").write_text(json.dumps(report, indent=1) + "\n")

    # per-row parts for the notebook
    cols = {k: base_t.column(k) for k in KEY}
    cols.update({g: pa.array(v.tolist()) for g, v in groups.items()})
    for name in names_all:
        for j, c in enumerate(COMPONENTS):
            cols[f"{name}_{c}"] = pa.array(parts[name][:, j])
    pq.write_table(pa.table(cols), args.out / "parts.parquet", compression="zstd")

    (args.out / "breakdown.md").write_text("\n".join(markdown(report, hz)) + "\n")
    print(f"wrote {args.out}/breakdown.json, breakdown.md, parts.parquet")
    return 0


def markdown(rep: dict, hz: dict) -> list[str]:
    """The report as Markdown (the tables the methodology section draws on)."""
    T = rep["tables"]
    md = ["# SGP4 minus truth: what the residual is made of (exploratory)", "",
          f"Sample: {rep['sample']['n_windows']} train-role windows (seed "
          f"{rep['sample']['seed']}), stratified by altitude band x solar bin x eccentricity "
          "bin, 10 per cell. Pooled rows (all, by solar bin, by eccentricity bin) weight "
          "every cell equally, not as the population does.", "",
          "Horizons used (s): " + ", ".join(f"{k} = {v:g}" for k, v in hz.items()), "",
          "## Runs", "", "| run | label | status | truth config | commit |",
          "|---|---|---|---|---|"]
    for rid, r in rep["runs"].items():
        md.append(f"| {rid} | {r['label']} | {r['status']} | {Path(r['truth_config']).name} "
                  f"| {r['commit'][:7]}{' (dirty)' if r['dirty'] else ''} |")
    rp = rep["reproduction"]
    md += ["", f"Baseline reproduction: {rp['windows']} windows regenerated; max |difference| "
           + ", ".join(f"{c} {v * 1e3:.2g} m" for c, v in rp["max_abs_diff_km"].items())
           + f"; same truth settings hash: {rp['truth_settings_sha256_equal']}. Gravity-only "
           "truths rebuilt against S0 reproduce their rows to "
           f"{rep['frame_rebuild_max_abs_km']:.2g} km.",
           "", "Cells: median |.| / p95 |.| (signed median), km. Every part is SGP4 minus truth "
           "in sign, in the curvilinear RTN frame of SGP4 with B*.", ""]
    for g, title in (("altitude_band", "altitude band"), ("solar_activity_bin", "solar bin"),
                     ("eccentricity_bin", "eccentricity bin")):
        md += [f"## Gravity-only split by {title}", ""]
        for c in COMPONENTS:
            md += md_parts_table(f"{c}", T[g], ("baseline", *SPLIT_GRAVITY_ONLY), hz, c)
    md += ["## Split as specified (SGP4 keeps its drag term), by altitude band", ""]
    for c in COMPONENTS:
        md += md_parts_table(c, T["altitude_band"], ("baseline", *SPLIT_AS_SPECIFIED), hz, c)
    md += ["## Sub-parts and the gravity-only comparison of the earlier check", ""]
    md += md_parts_table("T", T["altitude_band"], (*SUBPARTS, *EXTRA), hz, "T")
    md += md_parts_table("position difference (3-D norm)", T["altitude_band"],
                         ("baseline", *SUBPARTS, *EXTRA), hz, "norm", signed=False)
    md += ["## Drag sub-parts by altitude band x solar bin", ""]
    md += md_parts_table("T", rep["tables_band_x_solar_bin"],
                         ("baseline", "drag_model_difference", *SUBPARTS,
                          "sgp4_bstar0_vs_truth"), hz, "T")
    md += ["## Additivity and order checks, by altitude band", "",
           "Closures are the baseline minus the sum of its parts.", ""]
    md += md_parts_table("T", T["altitude_band"], CHECKS, hz, "T", signed=False)
    md += md_parts_table("position difference (3-D norm)", T["altitude_band"], CHECKS, hz,
                         "norm", signed=False)
    md += ["## Which part dominates (gravity-only split)", "",
           "Share of windows in which each part is the largest position difference; "
           "cancellation ratio = median of |baseline| / (sum of |part|).", "",
           "| band | horizon | " + " | ".join(LABELS[n] for n in SPLIT_GRAVITY_ONLY)
           + " | cancellation ratio |", "|---|---|" + "---|" * (len(SPLIT_GRAVITY_ONLY) + 1)]
    for b, by_h in rep["dominance_gravity_only_split"]["altitude_band"].items():
        for i, h in enumerate(hz):
            d = by_h[h]
            md.append(f"| {b if i == 0 else ''} | {h} | "
                      + " | ".join(f"{d['largest_share'][n]:.2f}" for n in SPLIT_GRAVITY_ONLY)
                      + f" | {fmt(d['cancellation_ratio_median'])} |")
    md += ["", f"## Offset at the first horizon ({rep['first_horizon_s']:g} s), by band", "",
           "Cells: median |.| / p95 |.| (signed median), km.", "",
           "| run | band | R | T | N |", "|---|---|---|---|---|"]
    for name, by_b in rep["first_horizon_offset_by_band"].items():
        for i, (b, s) in enumerate(by_b.items()):
            md.append(f"| {name if i == 0 else ''} | {b} | " + " | ".join(
                f"{fmt(s[c]['med_abs'])} / {fmt(s[c]['p95_abs'])} ({fmt(s[c]['med_signed'])})"
                for c in COMPONENTS) + " |")
    md += ["", "N at the first horizon, 250-400 km, by eccentricity bin: median |N| / p95 "
           "(signed median), km.", "", "| run | " + " | ".join(
               rep["first_horizon_n_250_400_by_eccentricity"]["baseline"]) + " |",
           "|---|" + "---|" * len(rep["first_horizon_n_250_400_by_eccentricity"]["baseline"])]
    for name, by_e in rep["first_horizon_n_250_400_by_eccentricity"].items():
        md.append(f"| {name} | " + " | ".join(
            f"{fmt(s['med_abs'])} / {fmt(s['p95_abs'])} ({fmt(s['med_signed'])})"
            for s in by_e.values()) + " |")
    mf = rep["fit_misfit"]
    md += ["", "## Fitted-start misfit (RMS, m) by band and run", "",
           "Cells: median / p90 / max.", "",
           "| band | " + " | ".join(next(iter(mf["by_band"].values()))) + " |",
           "|---|" + "---|" * len(next(iter(mf["by_band"].values())))]
    for b, by_r in mf["by_band"].items():
        md.append(f"| {b} | " + " | ".join(
            f"{fmt(s['median'])} / {fmt(s['p90'])} / {fmt(s['max'])}" for s in by_r.values())
            + " |")
    md += ["", f"Windows flagged `fit_rms_above_threshold`: {mf['flagged_windows']}.", "",
           "Spearman rank correlations at 250-400 km (per window):", ""]
    for k, v in mf["low_band_spearman"].items():
        if isinstance(v, dict):
            md += [f"- {k}: " + "; ".join(f"{n} {fmt(x)}" for n, x in v.items())]
        else:
            md += [f"- {k}: {fmt(v)}"]
    return md


if __name__ == "__main__":
    sys.exit(main())
