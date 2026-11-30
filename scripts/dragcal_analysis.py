"""What calibrated truth drag does to SGP4's error against truth (exploratory).

    uv run python scripts/dragcal_analysis.py \\
        --sample data/derived/breakdown/windows \\
        --sample-bstar0 data/derived/breakdown/windows_bstar0 \\
        --baseline-run data/derived/residuals/first_batch_v5 \\
        --breakdown-runs data/derived/breakdown/runs \\
        --runs data/derived/dragcal/runs \\
        --space-weather data/raw/celestrak/SW-All.txt \\
        --area-to-mass data/derived/dragcal/area_to_mass/area_to_mass.parquet \\
        --out data/derived/dragcal/report

Inputs: the breakdown's stratified train-role sample and its drag-free variant runs
(``scripts/breakdown_analysis.py``; drag-free truths don't depend on the A/m rule, so
they are reused), the first batch's rows for the "current" truth (A/m from B*, the
rule ``config/truth.toml`` had until 2026-11-29; it now has rule A), and the runs of
``generate_residuals.py`` on the same sample in ``--runs``:

=========================  =======================================================
run id                     truth config
=========================  =======================================================
``baseline_rerun``         ``config/truth.toml`` as it was (B* rule; to reproduce now:
                           ``config/truth_variants/drag_bstar.toml``), for timing
``drag_density_ratio``     ``config/truth_variants/drag_density_ratio.toml`` (A)
``drag_decay_match``       ``config/truth_variants/drag_decay_match.toml`` (B)
=========================  =======================================================

For each truth (current, A, B) the breakdown's gravity-only split is recomputed with
that truth as the baseline (``breakdown_analysis.split_parts``): SGP4 gravity theory
against J2-J4 and the higher zonals (the same under every truth), the drag-model
difference (SGP4's own drag displacement minus truth's drag effect), and SGP4 with
B* = 0 against truth. The interaction check needs a J2-J4 run with the same drag and is
not recomputed for A and B (``interaction`` is omitted for them).

Reported (``dragcal.json``, ``dragcal.md``): the target (SGP4 minus truth) under each
truth by band and horizon; the drag parts at four horizons by band, solar bin and
eccentricity bin; truth's drag effect over SGP4's own; the spread of the target across
solar bins; how the drag mismatch left in the target tracks the change in space weather
during the window; where SGP4 with B* = 0 beats SGP4; which part dominates; the fitted start's
misfit; the truth cost per window from the generation logs; and the rerun's
reproduction of the first batch. ``parts.parquet`` holds per-row parts of every truth.

**Train role only**: every loader refuses other split labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orbit_correction import cheap_prop, generation, residuals

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import breakdown_analysis as BA  # noqa: E402

ALLOWED = BA.ALLOWED
#: Breakdown runs reused (drag-free truths and the J2-J4 drag run).
BREAKDOWN_RUNS = {"no_drag": "ND", "low_order_no_drag": "LO", "low_order_drag": "LOD",
                  "no_drag_sgp4_bstar0": "ND0", "low_order_no_drag_sgp4_bstar0": "LO0"}
#: Truths compared: name -> run id in --runs (None: the first batch's rows).
TRUTHS = {"current": None, "density_ratio": "drag_density_ratio",
          "decay_match": "drag_decay_match"}
RERUN = "baseline_rerun"
PARTS = ("baseline", "drag_model_difference", "sgp4_own_drag", "truth_drag",
         "sgp4_gravity_vs_j2j4", "higher_zonals", "sgp4_bstar0_vs_truth",
         "closure_gravity_only")
LABELS = {**BA.LABELS, "baseline": "target (SGP4 - truth)"}
COST_FIELDS = ("truth_wall_s", "truth_n_evaluations", "fit_wall_s", "fit_n_evaluations",
               "fit_iterations")


def parts_for(b, base):
    """The gravity-only split with ``b`` as the baseline residual (n, 3)."""
    p = BA.split_parts(b, base["ND"], base["LO"], base["LOD"], base["rho_s0"],
                       base["rho_t36p"], base["rho_t4p"], base["LO0"])
    p["baseline"] = b
    return p


def target_table(tables: dict, hz: dict) -> dict:
    """{band: {horizon: {truth: {R|T|N|norm: {med, p95}}}}} of the target."""
    out: dict = {}
    for truth, tab in tables.items():
        for band, by_h in tab["altitude_band"].items():
            for h in hz:
                cell = out.setdefault(band, {}).setdefault(h, {})
                cell[truth] = {c: {"med": by_h[h]["baseline"][c]["med_abs"],
                                   "p95": by_h[h]["baseline"][c]["p95_abs"]}
                               for c in (*BA.COMPONENTS, "norm")}
    return out


def solar_spread(tables_cross: dict, hz: dict, part: str) -> dict:
    """Per truth, band and horizon: median |T| of ``part`` in each solar bin and the
    spread max / min across the bins."""
    out: dict = {}
    for truth, tab in tables_cross.items():
        for key, by_h in tab.items():
            band, sbin = key.split(", ")
            for h in hz:
                cell = out.setdefault(truth, {}).setdefault(band, {}).setdefault(h, {})
                cell[sbin] = by_h[h][part]["T"]["med_abs"]
    for truth in out:
        for band in out[truth]:
            for cell in out[truth][band].values():
                v = [x for x in cell.values() if x]
                cell["spread"] = max(v) / min(v) if v else None
    return out


def bstar0_table(parts: dict, groups: dict, dt: np.ndarray, hz: dict) -> dict:
    """Per truth, band and horizon: median |.| (norm and T) of SGP4 and of SGP4 with
    B* = 0 against truth, and the share of windows where B* = 0 is closer (norm)."""
    out: dict = {}
    band = groups["altitude_band"]
    for truth, p in parts.items():
        for b in sorted(set(band.tolist())):
            for h, hv in hz.items():
                sel = (band == b) & (dt == hv)
                s = np.linalg.norm(p["baseline"][sel], axis=1)
                z = np.linalg.norm(p["sgp4_bstar0_vs_truth"][sel], axis=1)
                out.setdefault(truth, {}).setdefault(b, {})[h] = {
                    "sgp4_norm_med": float(np.median(s)), "bstar0_norm_med": float(np.median(z)),
                    "sgp4_T_med": float(np.median(np.abs(p["baseline"][sel, 1]))),
                    "bstar0_T_med": float(np.median(np.abs(p["sgp4_bstar0_vs_truth"][sel, 1]))),
                    "share_bstar0_closer": float(np.mean(z < s)),
                }
    return out


def drag_ratio_table(parts: dict, groups: dict, dt: np.ndarray, hz: dict) -> dict:
    """Per truth, band and horizon: truth's drag displacement over SGP4's own in T, per
    window (median and 5-95th percentiles of the signed ratio). ``truth_drag`` is in the
    residual's sign (SGP4 minus truth), so the ratio is ``-truth_drag / sgp4_own_drag``:
    1 means truth moves along-track as SGP4's drag term does; 0 means truth has no drag.
    At short horizons both are dominated by what the fitted start absorbs, so the ratio
    is not a drag measure there."""
    out: dict = {}
    band = groups["altitude_band"]
    for truth, p in parts.items():
        for b in sorted(set(band.tolist())):
            for h, hv in hz.items():
                sel = (band == b) & (dt == hv)
                own = p["sgp4_own_drag"][sel, 1]
                ok = np.abs(own) > 0
                r = -p["truth_drag"][sel, 1][ok] / own[ok]
                q = np.percentile(r, [5, 50, 95]) if r.size else [None] * 3
                out.setdefault(truth, {}).setdefault(b, {})[h] = {
                    "n": int(r.size), "p5": float(q[0]), "median": float(q[1]),
                    "p95": float(q[2])}
    return out


def space_weather_change(sw, t0_tt_s: float, horizon_s: float,
                         before_s: float = 0.25 * 86400.0) -> tuple[float, float]:
    """How space weather during a window differs from the span before its epoch.

    Returns ``(dAp, dF107)``: the mean 3-hour ap over ``[t0, t0 + horizon)`` (every 3 h)
    minus the mean over ``[t0 - before, t0)``, and the same for the previous day's
    observed F10.7 (what NRLMSISE-00 reads as daily flux; daily steps, or the value at
    the start for spans under a day). ``before`` defaults to the fit span, over which
    the calibrated rules set A/m. Values from ``SpaceWeather.observed``.
    """
    def mean_ap(a, b):
        return float(np.mean([sw.observed(t).ap_3h_current
                              for t in np.arange(a, b, 3 * 3600.0)]))

    def mean_f107(a, b):
        ts = np.arange(a, b, 86400.0) if b - a >= 86400.0 else np.array([a])
        return float(np.mean([sw.observed(t).f107_obs_prev_day_sfu for t in ts]))

    t0 = float(t0_tt_s)
    return (mean_ap(t0, t0 + horizon_s) - mean_ap(t0 - before_s, t0),
            mean_f107(t0, t0 + horizon_s) - mean_f107(t0 - before_s, t0))


def space_weather_dependence(parts: dict, groups: dict, dt: np.ndarray, t0: np.ndarray,
                             hz: dict, sw) -> dict:
    """Per truth, band and horizon (1 d and longer): the drag mismatch left in the
    target as a fraction of SGP4's own drag displacement, ``m = drag_model_difference_T
    / sgp4_own_drag_T`` (median |m|), and its Spearman rank correlation with the change
    in ap and in F10.7 during the window (:func:`space_weather_change`). A calibrated
    truth that leaves a target driven by space weather shows a strong correlation; one
    whose target is SGP4's B* term shows none."""
    out: dict = {}
    band = groups["altitude_band"]
    for h, hv in hz.items():
        if hv < 0.5 * 86400.0:  # 1 h: the fitted start, not drag, dominates
            continue
        at = dt == hv
        change = {float(x): space_weather_change(sw, x, hv) for x in np.unique(t0[at])}
        dap = np.array([change[float(x)][0] for x in t0])
        df = np.array([change[float(x)][1] for x in t0])
        for truth, p in parts.items():
            own = p["sgp4_own_drag"][:, 1]
            m = np.divide(p["drag_model_difference"][:, 1], own, out=np.full(own.size, np.nan),
                          where=np.abs(own) > 0)
            for b in sorted(set(band.tolist())):
                sel = at & (band == b)
                out.setdefault(truth, {}).setdefault(b, {})[h] = {
                    "n": int(sel.sum()),
                    "median_abs_fraction": float(np.nanmedian(np.abs(m[sel]))),
                    "spearman_dap": BA.spearman(m[sel], dap[sel]),
                    "spearman_df107": BA.spearman(m[sel], df[sel]),
                }
    return out


def log_table(logs: dict, wins: list, wband: np.ndarray) -> dict:
    """Cost and fit misfit from the generation logs: per run and band, medians (and
    means of the cost fields over all windows)."""
    out: dict = {}
    for name, lg in logs.items():
        cell = {"all": {}, "by_band": {}}
        for f in (*COST_FIELDS, "fit_rms_m"):
            v = np.array([lg[k][f] for k in wins], dtype=float)
            cell["all"][f] = {"median": float(np.median(v)), "mean": float(np.mean(v)),
                              "sum": float(np.sum(v))}
            for b in sorted(set(wband.tolist())):
                sel = wband == b
                cell["by_band"].setdefault(b, {})[f] = {
                    "median": float(np.median(v[sel])), "mean": float(np.mean(v[sel])),
                    "p90": float(np.percentile(v[sel], 90))}
        cell["flagged"] = sum("fit_rms_above_threshold" in (lg[k].get("flags") or [])
                              for k in wins)
        cell["status"] = dict(sorted({s: sum(lg[k]["status"] == s for k in wins)
                                      for s in {lg[k]["status"] for k in wins}}.items()))
        out[name] = cell
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--sample-bstar0", type=Path, required=True)
    p.add_argument("--baseline-run", type=Path, required=True)
    p.add_argument("--breakdown-runs", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--space-weather", type=Path, required=True,
                   help="CelesTrak SW-All.txt (the space-weather dependence)")
    p.add_argument("--area-to-mass", type=Path, default=None,
                   help="area_to_mass.parquet (scripts/dragcal_area_to_mass.py), to report "
                        "the calibration of dropped windows")
    args = p.parse_args(argv)
    generation.check_same_checkout(REPO)
    code = generation.code_provenance(REPO)

    # ---- sample (as the breakdown loads it) ----
    wman = json.loads((args.sample / "windows_manifest.json").read_text())
    if generation.file_sha256(args.sample / "windows.parquet") != wman["windows_sha256"]:
        raise SystemExit("the sample's windows file is not the one its manifest records")
    sample = pq.read_table(args.sample / "windows.parquet")
    if set(sample.column("split").to_pylist()) != ALLOWED:
        raise SystemExit("the sample holds windows other than train")
    order = np.lexsort((sample.column("epoch_tt_s").to_numpy(),
                        sample.column("norad_id").to_numpy()))
    sample = sample.take(pa.array(order))
    s0 = pq.read_table(args.sample_bstar0 / "windows.parquet").take(pa.array(order))
    if (s0.column("norad_id").to_pylist() != sample.column("norad_id").to_pylist()
            or s0.column("epoch_tt_s").to_pylist() != sample.column("epoch_tt_s").to_pylist()
            or np.any(s0.column("bstar_per_earth_radii").to_numpy() != 0.0)):
        raise SystemExit("the B* = 0 sample is not the sample with B* set to 0")
    wins = set(zip(sample.column("norad_id").to_pylist(),
                   sample.column("epoch_tt_s").to_pylist(), strict=True))
    win_keys = sorted(wins)

    # ---- logs first: a stronger truth drag can end a window in re-entry, which drops
    # it; the parts are compared on the windows every truth kept, and the dropped ones
    # are reported ----
    base_log = BA.load_log(args.baseline_run, wins)
    run_ids = [RERUN, *(r for r in TRUTHS.values() if r)]
    logs = {rid: BA.load_log(args.runs / rid) for rid in run_ids}
    mans = {rid: json.loads((args.runs / rid / "run_manifest.json").read_text())
            for rid in run_ids}
    for rid in run_ids:
        if set(logs[rid]) != wins:
            raise SystemExit(f"{rid}: the log doesn't cover exactly the sample's windows")
    a2m = {}
    if args.area_to_mass:
        for r in pq.read_table(args.area_to_mass).to_pylist():
            a2m[(r["norad_id"], r["epoch_tt_s"])] = r
    srow = {(r["norad_id"], r["epoch_tt_s"]): r for r in sample.to_pylist()}
    dropped, dropped_keys = [], set()
    for rid in run_ids:
        for k in win_keys:
            rec = logs[rid][k]
            if rec["status"] != "ok":
                dropped_keys.add(k)
                cal = a2m.get(k, {})
                dropped.append({
                    "run": rid, "norad_id": k[0], "epoch_utc": rec["epoch_utc"],
                    "status": rec["status"], "message": rec["message"],
                    "altitude_band": rec["altitude_band"],
                    "solar_activity_bin": rec["solar_activity_bin"],
                    "object_type": srow[k]["object_type"],
                    "perigee_alt_km": srow[k]["perigee_alt_km"],
                    "eccentricity": srow[k]["eccentricity"],
                    "bstar": srow[k]["bstar_per_earth_radii"],
                    "k_density_ratio": cal.get("k_density_ratio"),
                    "k_decay_match": cal.get("k_decay_match"),
                    "a2m_decay_match": cal.get("a2m_decay_match")})
    common = wins - dropped_keys
    keep = np.array([(a, b) in common for a, b in zip(
        sample.column("norad_id").to_pylist(), sample.column("epoch_tt_s").to_pylist(),
        strict=True)])
    sample, s0 = sample.filter(pa.array(keep)), s0.filter(pa.array(keep))

    # ---- rows, on the common windows ----
    base_t = BA.load_rows(args.baseline_run, common)
    brk = {short: BA.load_rows(args.breakdown_runs / rid, common)
           for rid, short in BREAKDOWN_RUNS.items()}
    for rid, short in BREAKDOWN_RUNS.items():
        BA.check_aligned(base_t, brk[short], rid)
    rows = {rid: BA.load_rows(args.runs / rid, common) for rid in run_ids}
    for rid in run_ids:
        BA.check_aligned(base_t, rows[rid], rid)
    if len({(k[0], k[1]) for k in BA.keys_of(base_t)}) != len(common):
        raise SystemExit("the baseline run lacks rows for some sample windows")

    dt = base_t.column("dt_s").to_numpy()
    grid = np.unique(dt)
    n_h = grid.size
    if dt.size != len(common) * n_h or not np.array_equal(dt.reshape(-1, n_h)[0], grid):
        raise SystemExit("rows are not one full horizon grid per window")
    hz = BA.nearest_horizons(dt)

    # ---- the rerun of the current truth reproduces the first batch ----
    diff = BA.rtn(rows[RERUN]) - BA.rtn(base_t)
    repro = {"windows": len(common),
             "max_abs_diff_km": dict(zip(BA.COMPONENTS, np.abs(diff).max(axis=0).tolist(),
                                         strict=True)),
             "truth_settings_sha256_equal": mans[RERUN]["plan"]["truth_settings_sha256"]
             == json.loads((args.baseline_run / "run_manifest.json").read_text())["plan"][
                 "truth_settings_sha256"]}

    # ---- gravity-only truths measured against SGP4 with B* (as the breakdown does) ----
    sg = cheap_prop.propagate_sgp4_from_epoch(sample, grid)
    sg0 = cheap_prop.propagate_sgp4_from_epoch(s0, grid)
    if not all(r.status.ok for r in (*sg, *sg0)):
        raise SystemExit("SGP4 did not cover every window on the grid")
    res = {k: BA.rtn(v) for k, v in brk.items()}
    rho_s0 = np.empty_like(res["ND"])
    rho_t36p = np.empty_like(res["ND"])
    rho_t4p = np.empty_like(res["ND"])
    for w, (a, b) in enumerate(zip(sg, sg0, strict=True)):
        sl = slice(w * n_h, (w + 1) * n_h)
        ra, va = a.trajectory.r_gcrf_km, a.trajectory.v_gcrf_km_s
        rb, vb = b.trajectory.r_gcrf_km, b.trajectory.v_gcrf_km_s
        rho_s0[sl] = residuals.rtn_from_window(ra, va, rb)
        rho_t36p[sl] = BA.to_common_frame(ra, va, rb, vb, res["ND0"][sl])
        rho_t4p[sl] = BA.to_common_frame(ra, va, rb, vb, res["LO0"][sl])
    base = {**res, "rho_s0": rho_s0, "rho_t36p": rho_t36p, "rho_t4p": rho_t4p}

    truth_res = {"current": BA.rtn(base_t),
                 **{name: BA.rtn(rows[rid]) for name, rid in TRUTHS.items() if rid}}
    parts = {name: parts_for(b, base) for name, b in truth_res.items()}
    for name in TRUTHS:
        if name != "current":
            parts[name].pop("interaction")  # needs a J2-J4 run with the same drag

    nid = base_t.column("norad_id").to_pylist()
    t0 = base_t.column("start_epoch_tt_s").to_pylist()
    groups = {
        "altitude_band": np.array(base_t.column("altitude_band").to_pylist()),
        "solar_activity_bin": np.array(base_t.column("solar_activity_bin").to_pylist()),
        "eccentricity_bin": np.array([base_log[(a, b)]["eccentricity_bin"]
                                      for a, b in zip(nid, t0, strict=True)]),
    }
    cross = {"band_x_solar_bin": np.array([f"{a}, {b}" for a, b in zip(
        groups["altitude_band"], groups["solar_activity_bin"], strict=True)])}

    tables = {n: BA.grouped(p, PARTS, groups, dt, hz) for n, p in parts.items()}
    tables_cross = {n: BA.grouped(p, ("baseline", "truth_drag", "drag_model_difference"),
                                  cross, dt, hz)["band_x_solar_bin"] for n, p in parts.items()}
    dom = {n: BA.dominance(p, BA.SPLIT_GRAVITY_ONLY, groups, dt, hz) for n, p in parts.items()}
    wband = np.array([base_log[k]["altitude_band"] for k in win_keys])
    closure = {n: float(np.abs(p["closure_gravity_only"]).max()) for n, p in parts.items()}

    from orbit_correction.spaceweather import parse_spaceweather

    sw_dep = space_weather_dependence(parts, groups, dt, np.asarray(t0, dtype=float), hz,
                                      parse_spaceweather(args.space_weather))

    report = {
        "code": code,
        "space_weather_source_sha256": generation.file_sha256(args.space_weather),
        "sample": {"path": str(args.sample.resolve()), "windows_sha256": wman["windows_sha256"],
                   "n_windows": len(wins), "seed": wman["seed"],
                   "n_windows_compared": len(common)},
        "dropped_windows": dropped,
        "runs": {rid: {"label": m.get("label"), "status": m["status"],
                       "truth_config": m["truth"]["config_path"],
                       "area_to_mass_rule": m["truth"]["settings"].get("area_to_mass_rule"),
                       "commit": m["plan"]["code"]["commit"], "dirty": m["plan"]["code"]["dirty"],
                       "plan_sha256": m["plan_sha256"], "workers": m.get("last_call", {}).get(
                           "workers"), "wall_s": m.get("last_call", {}).get("wall_s")}
                 for rid, m in mans.items()},
        "horizons_used_s": hz,
        "reproduction_rerun_vs_first_batch": repro,
        "closure_gravity_only_max_abs_km": closure,
        "target": target_table(tables, hz),
        "tables": tables,
        "solar_spread_target": solar_spread(tables_cross, hz, "baseline"),
        "solar_spread_truth_drag": solar_spread(tables_cross, hz, "truth_drag"),
        "solar_spread_drag_model_difference": solar_spread(tables_cross, hz,
                                                           "drag_model_difference"),
        "bstar0_vs_sgp4": bstar0_table(parts, groups, dt, hz),
        "truth_drag_over_sgp4_drag_T": drag_ratio_table(parts, groups, dt, hz),
        "space_weather_dependence": sw_dep,
        "dominance_gravity_only_split": dom,
        "logs": log_table({"current (rerun)": logs[RERUN],
                           **{n: logs[r] for n, r in TRUTHS.items() if r}}, win_keys, wband),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dragcal.json").write_text(json.dumps(report, indent=1) + "\n")

    cols = {k: base_t.column(k) for k in BA.KEY}
    cols.update({g: pa.array(v.tolist()) for g, v in groups.items()})
    for truth, pp in parts.items():
        for name in PARTS:
            for j, c in enumerate(BA.COMPONENTS):
                cols[f"{truth}__{name}_{c}"] = pa.array(pp[name][:, j])
    pq.write_table(pa.table(cols), args.out / "parts.parquet", compression="zstd")
    (args.out / "dragcal.md").write_text("\n".join(markdown(report, hz)) + "\n")
    print(f"wrote {args.out}/dragcal.json, dragcal.md, parts.parquet")
    return 0


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------

fmt = BA.fmt
NAMES = {"current": "current (A/m from B*)", "density_ratio": "A: density ratio",
         "decay_match": "B: decay match"}


def markdown(rep: dict, hz: dict) -> list[str]:
    truths = list(TRUTHS)
    out = ["# Calibrated truth drag: what the target becomes (exploratory)", "",
           f"Analysis code commit {rep['code']['commit'][:12]} (dirty: {rep['code']['dirty']}). "
           f"Sample: {rep['sample']['n_windows']} train-role windows "
           f"(`{rep['sample']['windows_sha256'][:12]}`); parts and targets on the "
           f"{rep['sample']['n_windows_compared']} every truth kept. Median / p95 of |.|, km.",
           "", "Windows a truth dropped:", "",
           "| run | NORAD | type | epoch | band | solar bin | perigee km | e | B* | k (A / B) "
           "| A/m (B) | status |", "|---|---|---|---|---|---|---|---|---|---|---|---|",
           *(f"| {d['run']} | {d['norad_id']} | {d['object_type']} | {d['epoch_utc'][:10]} | "
             f"{d['altitude_band']} | {d['solar_activity_bin']} | {d['perigee_alt_km']:.0f} | "
             f"{d['eccentricity']:.4f} | {d['bstar']:.2e} | {fmt(d['k_density_ratio'])} / "
             f"{fmt(d['k_decay_match'])} | {fmt(d['a2m_decay_match'])} | {d['status']} |"
             for d in rep["dropped_windows"]), "",
           "Runs: " + "; ".join(f"`{k}` {v['status']} (rule {v['area_to_mass_rule']}, "
                                f"commit {v['commit'][:8]}, dirty {v['dirty']})"
                                for k, v in rep["runs"].items()), "",
           f"Rerun of the current truth against the first batch: max |diff| "
           f"{ {k: f'{v:.2e}' for k, v in rep['reproduction_rerun_vs_first_batch']['max_abs_diff_km'].items()} } km; "  # noqa: E501
           f"truth settings hash equal: "
           f"{rep['reproduction_rerun_vs_first_batch']['truth_settings_sha256_equal']}.", "",
           f"Closure of the gravity-only split (max |.|, km): "
           f"{ {k: f'{v:.1e}' for k, v in rep['closure_gravity_only_max_abs_km'].items()} }.",
           ""]
    for comp in ("T", "R", "N"):
        out += [f"## Target |{comp}| by band and horizon", "",
                "| band | horizon | " + " | ".join(NAMES[t] for t in truths) + " |",
                "|---|---|" + "---|" * len(truths)]
        for band, by_h in rep["target"].items():
            for i, h in enumerate(hz):
                cells = [f"{fmt(by_h[h][t][comp]['med'])} / {fmt(by_h[h][t][comp]['p95'])}"
                         for t in truths]
                out.append(f"| {band if i == 0 else ''} | {h} | " + " | ".join(cells) + " |")
        out.append("")
    out += ["## Truth's drag effect over SGP4's own drag displacement (T, per window)", "",
            "Median (p5 - p95) of -truth_drag / sgp4_own_drag (signed). 1 = truth moves "
            "along-track as SGP4's drag term does, 0 = no truth drag. At 1 h both are mostly "
            "what the fitted start absorbs.",
            "", "| band | horizon | " + " | ".join(NAMES[t] for t in truths) + " |",
            "|---|---|" + "---|" * len(truths)]
    dr = rep["truth_drag_over_sgp4_drag_T"]
    for band in dr[truths[0]]:
        for i, h in enumerate(hz):
            cells = [f"{fmt(dr[t][band][h]['median'])} ({fmt(dr[t][band][h]['p5'])} - "
                     f"{fmt(dr[t][band][h]['p95'])})" for t in truths]
            out.append(f"| {band if i == 0 else ''} | {h} | " + " | ".join(cells) + " |")
    out.append("")
    for key, title in (("solar_spread_target", "target"),
                       ("solar_spread_drag_model_difference", "drag-model difference"),
                       ("solar_spread_truth_drag", "truth's drag effect")):
        out += [f"## Median |T| of the {title} by solar bin, and the spread (max / min)", "",
                "| band | horizon | truth | <90 | 90-150 | >=150 | spread |",
                "|---|---|---|---|---|---|---|"]
        sp = rep[key]
        for band in sp[truths[0]]:
            for h in hz:
                for t in truths:
                    c = sp[t][band][h]
                    bins = sorted(k for k in c if k != "spread")
                    vals = " | ".join(fmt(c[b]) for b in _solar_order(bins))
                    out.append(f"| {band} | {h} | {NAMES[t]} | {vals} | {fmt(c['spread'])} |")
        out.append("")
    out += ["## Space-weather dependence of the drag mismatch", "",
            "m = drag-model difference T / SGP4's own drag displacement T, per window: median "
            "|m|, and Spearman correlation of m with the change in 3-hour ap and in F10.7 "
            "during the window against the fit span before the epoch.", "",
            "| band | horizon | " + " | ".join(f"{NAMES[t]}: median abs m / rho(ap) / rho(F10.7)"
                                             for t in truths) + " |",
            "|---|---|" + "---|" * len(truths)]
    swd = rep["space_weather_dependence"]
    for band in swd[truths[0]]:
        for i, h in enumerate(swd[truths[0]][band]):
            cells = [f"{fmt(swd[t][band][h]['median_abs_fraction'])} / "
                     f"{swd[t][band][h]['spearman_dap']:+.2f} / "
                     f"{swd[t][band][h]['spearman_df107']:+.2f}" for t in truths]
            out.append(f"| {band if i == 0 else ''} | {h} | " + " | ".join(cells) + " |")
    out.append("")
    out += ["## SGP4 with B* = 0 against SGP4 (position norm, median km; share of windows "
            "where B* = 0 is closer)", "",
            "| band | horizon | " + " | ".join(NAMES[t] for t in truths) + " |",
            "|---|---|" + "---|" * len(truths)]
    bz = rep["bstar0_vs_sgp4"]
    for band in bz[truths[0]]:
        for i, h in enumerate(hz):
            cells = [f"{fmt(bz[t][band][h]['bstar0_norm_med'])} vs "
                     f"{fmt(bz[t][band][h]['sgp4_norm_med'])} "
                     f"({bz[t][band][h]['share_bstar0_closer']:.0%})" for t in truths]
            out.append(f"| {band if i == 0 else ''} | {h} | " + " | ".join(cells) + " |")
    out.append("")
    out += ["## Largest part (position norm), share of windows", "",
            "| band | horizon | truth | gravity theory | higher zonals | drag-model difference |",
            "|---|---|---|---|---|---|"]
    for band in rep["dominance_gravity_only_split"]["current"]["altitude_band"]:
        for h in hz:
            for t in truths:
                d = rep["dominance_gravity_only_split"][t]["altitude_band"][band][h]
                s = d["largest_share"]
                out.append(f"| {band} | {h} | {NAMES[t]} | " + " | ".join(
                    f"{s[n]:.0%}" for n in BA.SPLIT_GRAVITY_ONLY) + " |")
    out.append("")
    lg = rep["logs"]
    out += ["## Truth cost and fit misfit per window (generation logs)", "",
            "| run | truth wall s (median / mean) | truth evaluations (median) | fit wall s "
            "(median) | fit evaluations (median) | fit passes (median) | statuses | "
            "fit-misfit flags |", "|---|---|---|---|---|---|---|---|"]
    for name, c in lg.items():
        a = c["all"]
        out.append(f"| {name} | {fmt(a['truth_wall_s']['median'])} / "
                   f"{fmt(a['truth_wall_s']['mean'])} | {fmt(a['truth_n_evaluations']['median'])}"
                   f" | {fmt(a['fit_wall_s']['median'])} | "
                   f"{fmt(a['fit_n_evaluations']['median'])} | "
                   f"{fmt(a['fit_iterations']['median'])} | {c['status']} | {c['flagged']} |")
    out += ["", "| band | " + " | ".join(f"{n}: truth s / fit RMS m (median)" for n in lg) + " |",
            "|---|" + "---|" * len(lg)]
    for band in lg["current (rerun)"]["by_band"]:
        out.append(f"| {band} | " + " | ".join(
            f"{fmt(c['by_band'][band]['truth_wall_s']['median'])} / "
            f"{fmt(c['by_band'][band]['fit_rms_m']['median'])}" for c in lg.values()) + " |")
    out.append("")
    names = ("baseline", "drag_model_difference", "sgp4_own_drag", "truth_drag",
             "sgp4_gravity_vs_j2j4", "higher_zonals", "sgp4_bstar0_vs_truth")
    for t in truths:
        out += [f"## Parts under {NAMES[t]}", ""]
        for g in ("altitude_band", "solar_activity_bin", "eccentricity_bin"):
            for comp in ("T", "R", "N"):
                out += BA.md_parts_table(f"{NAMES[t]}: {comp} by {g}", rep["tables"][t][g],
                                         names, hz, comp)
    return out


def _solar_order(bins):
    order = {"<90": 0, "90-150": 1, ">=150": 2}
    return sorted(bins, key=lambda b: order.get(b, 9))


if __name__ == "__main__":
    sys.exit(main())
