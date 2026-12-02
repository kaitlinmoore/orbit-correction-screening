"""Calibrated area-to-mass ratios on the breakdown sample (exploratory).

    uv run --group datagen python scripts/dragcal_area_to_mass.py \\
        --sample data/derived/breakdown/windows \\
        --baseline-run data/derived/residuals/first_batch_v5 \\
        --gravity-only-run data/derived/breakdown/runs/no_drag_sgp4_bstar0 \\
        --space-weather data/raw/celestrak/SW-All.txt \\
        --out data/derived/dragcal/area_to_mass

For every window of the stratified train-role sample, the calibration factor k and the
calibrated A/m under each rule of ``truth_prop.calibrate_area_to_mass``, computed with
the same function and settings as the truth variants in ``config/truth_variants/``:

* ``density_ratio``: variant A (``drag_density_ratio.toml``), the last revolution before
  the epoch;
* ``decay_match``: variant B (``drag_decay_match.toml``), the 0.25-day fit span;
* ``decay_match_1d``, ``decay_match_3d``: variant B over 1 and 3 days before the epoch, a
  span sensitivity only. The generation pipeline's samples and space-weather copy cover
  the fit span, so these two exist here and not as truth variants; their SGP4 samples
  are 120 s apart over 3 days (``fit_step_s`` 120, a sampling choice of this script).

The generation log does not record the A/m a truth run used, so this script recomputes
it; it is the same deterministic function on the same samples and space-weather values
(the script writes its own copy of the space-weather file over the sample's dates).

Also, per window, an order-of-magnitude span a *state-based* decay match would need:
SGP4's own decay rate (from its mean elements over the fit span) makes an along-track
drift ``s(t) = -(3/4) n adot t^2``; a fit of six state parameters absorbs the constant
and linear parts, leaving an RMS of ``(3/4) n |adot| tau^2 / sqrt(180)`` over a span tau.
Equating that with the window's gravity-only fit misfit (SGP4 without B* against drag-free
truth, the misfit no drag model can remove; from ``--gravity-only-run``) gives
``tau = sqrt(sqrt(180) sigma / (0.75 n |adot|))``.

**Train role only**: the loader refuses any other split label. Writes
``area_to_mass.parquet`` (one row per window), ``area_to_mass.json`` and
``area_to_mass.md`` (summaries by altitude band, object type, solar bin and eccentricity
bin, A against B, the span sensitivity, extremes against candidate flag thresholds) and
``run_info.json`` (inputs, hashes, code commit, timings) into ``--out``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orbit_correction import generation, truth_prop
from orbit_correction.cheap_prop import sgp4_epoch_states

REPO = Path(__file__).resolve().parents[1]
VARIANTS = REPO / "config" / "truth_variants"
ALLOWED = {"train"}
DAY = 86400.0
#: Spans of the decay-match sensitivity runs (days) and the long samples' spacing (s).
LONG_SPANS_D = (1.0, 3.0)
LONG_STEP_S = 120.0
#: Candidate flag thresholds on the calibrated A/m (m^2/kg) reported in the summary. The
#: B* filter's upper limit (B* 0.01) is 0.058 m^2/kg under the B* rule.
A2M_THRESHOLDS = (0.1, 0.3, 1.0, 3.0)
RULES = ("density_ratio", "decay_match", "decay_match_1d", "decay_match_3d")


def configs() -> dict[str, truth_prop.TruthConfig]:
    """The truth configuration of each rule (the variant files, and the long spans)."""
    a = truth_prop.load_truth_config(VARIANTS / "drag_density_ratio.toml")
    b = truth_prop.load_truth_config(VARIANTS / "drag_decay_match.toml")
    out = {"density_ratio": a, "decay_match": b}
    for d in LONG_SPANS_D:
        out[f"decay_match_{d:g}d"] = dataclasses.replace(
            b, fit_span_s=max(LONG_SPANS_D) * DAY, fit_step_s=LONG_STEP_S, decay_span_s=d * DAY)
    return out


# --------------------------------------------------------------------------------------
# Workers (spawned, one JVM each)
# --------------------------------------------------------------------------------------

_W: dict = {}


def _init(cfgs, sw_copy, apc):
    truth_prop.start_jvm(apc)
    _W.update(cfgs=cfgs, sw=sw_copy)


def _run(job):
    init, short, long_, bstar = job
    out = {}
    for name, cfg in _W["cfgs"].items():
        samples = short if name in ("density_ratio", "decay_match") else long_
        try:
            out[name] = dataclasses.asdict(
                truth_prop.calibrate_area_to_mass(init, samples, bstar, cfg, _W["sw"]))
        except Exception as exc:  # noqa: BLE001  (counted per window)
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def state_based_span_days(sgp4_decay_km: float, decay_span_s: float, a_km: float,
                          sigma_m: float, mu_m3_s2: float = 398600.8e9) -> float | None:
    """Span (days) over which SGP4's drag drift rises above a fit's misfit (module docstring).

    SGP4's semimajor axis falls at ``adot = |decay| / span``; the along-track drift that
    follows, ``s(t) = -(3/4) n adot t^2``, leaves an RMS of ``(3/4) n adot tau^2 /
    sqrt(180)`` about its best straight line over ``[0, tau]`` (the part a fit of the
    six state parameters can't absorb, to this order). Returns the tau at which that
    RMS equals ``sigma_m``, or None without a decay or a misfit.
    """
    if not (sgp4_decay_km and sigma_m and decay_span_s):
        return None
    adot = abs(sgp4_decay_km) * 1000.0 / decay_span_s
    n = math.sqrt(mu_m3_s2 / (a_km * 1000.0) ** 3)
    return math.sqrt(math.sqrt(180.0) * sigma_m / (0.75 * n * adot)) / DAY


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------


def quantiles(x) -> dict:
    x = np.asarray([v for v in x if v is not None and math.isfinite(v)], dtype=float)
    if not x.size:
        return {"n": 0}
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {"n": int(x.size), "min": float(x.min()), "p5": float(q[0]), "p25": float(q[1]),
            "median": float(q[2]), "p75": float(q[3]), "p95": float(q[4]),
            "max": float(x.max())}


def grouped_quantiles(rows, key, value) -> dict:
    groups = sorted({r[key] for r in rows})
    return {g: quantiles([r[value] for r in rows if r[key] == g]) for g in groups}


def summarize(rows: list[dict]) -> dict:
    s = {"n_windows": len(rows),
         "errors": {k: sum(r[f"k_{k}"] is None for r in rows) for k in RULES}}
    for key in ("altitude_band", "object_type", "solar_activity_bin", "eccentricity_bin"):
        s[f"by_{key}"] = {
            "k_density_ratio": grouped_quantiles(rows, key, "k_density_ratio"),
            "k_decay_match": grouped_quantiles(rows, key, "k_decay_match"),
            "a2m_bstar": grouped_quantiles(rows, key, "a2m_bstar"),
            "a2m_density_ratio": grouped_quantiles(rows, key, "a2m_density_ratio"),
            "a2m_decay_match": grouped_quantiles(rows, key, "a2m_decay_match"),
        }
    s["a_over_b"] = {
        "all": quantiles([r["a_over_b"] for r in rows]),
        "by_altitude_band": grouped_quantiles(rows, "altitude_band", "a_over_b"),
        "by_eccentricity_bin": grouped_quantiles(rows, "eccentricity_bin", "a_over_b"),
    }
    s["span_sensitivity"] = {
        f"k_decay_match_{d:g}d / k_decay_match": grouped_quantiles(
            rows, "altitude_band", f"b{d:g}d_over_b") for d in LONG_SPANS_D}
    s["span_sensitivity_by_solar_bin"] = {
        f"k_decay_match_{d:g}d / k_decay_match": grouped_quantiles(
            rows, "solar_activity_bin", f"b{d:g}d_over_b") for d in LONG_SPANS_D}
    s["state_based_span_needed_days"] = grouped_quantiles(
        rows, "altitude_band", "state_based_span_needed_d")
    thr = {}
    for rule in ("decay_match", "density_ratio"):
        thr[rule] = {}
        for t in A2M_THRESHOLDS:
            over = [r for r in rows if (r[f"a2m_{rule}"] or 0.0) > t]
            thr[rule][f"> {t:g} m^2/kg"] = {
                "n": len(over),
                "by_object_type": {o: sum(r["object_type"] == o for r in over)
                                   for o in sorted({r["object_type"] for r in rows})},
                "by_altitude_band": {b: sum(r["altitude_band"] == b for r in over)
                                     for b in sorted({r["altitude_band"] for r in rows})},
            }
    s["above_thresholds"] = thr
    top = sorted(rows, key=lambda r: -(r["a2m_decay_match"] or 0.0))[:15]
    s["largest_a2m_decay_match"] = [
        {k: r[k] for k in ("norad_id", "object_type", "satcat_name", "epoch_utc",
                           "perigee_alt_km", "eccentricity", "bstar", "rcs_m2",
                           "a2m_bstar", "k_decay_match", "a2m_decay_match",
                           "k_density_ratio")} for r in top]
    return s


def fmt(x, digits=3) -> str:
    if x is None:
        return "-"
    if x == 0:
        return "0"
    if abs(x) >= 1000 or abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.{digits}g}"


def md_quantile_table(title, tab, cols=("p5", "median", "p95", "max")) -> list[str]:
    out = [f"**{title}**", "", "| group | n | " + " | ".join(cols) + " |",
           "|---|---|" + "---|" * len(cols)]
    for g, q in tab.items():
        out.append(f"| {g} | {q.get('n', 0)} | "
                   + " | ".join(fmt(q.get(c)) for c in cols) + " |")
    return [*out, ""]


def markdown(s: dict, info: dict) -> list[str]:
    out = ["# Calibrated area-to-mass on the breakdown sample (exploratory)", "",
           f"{s['n_windows']} train-role windows. Code commit {info['code']['commit'][:12]}"
           f" (dirty: {info['code']['dirty']}). Calibration failures: {s['errors']}.", ""]
    for key in ("altitude_band", "object_type"):
        for v in ("k_density_ratio", "k_decay_match", "a2m_bstar", "a2m_decay_match"):
            out += md_quantile_table(f"{v} by {key}", s[f"by_{key}"][v])
    out += md_quantile_table("k_decay_match by solar_activity_bin",
                             s["by_solar_activity_bin"]["k_decay_match"])
    out += md_quantile_table("k_decay_match by eccentricity_bin",
                             s["by_eccentricity_bin"]["k_decay_match"])
    out += md_quantile_table("A over B (k_density_ratio / k_decay_match), by band",
                             s["a_over_b"]["by_altitude_band"], ("p5", "median", "p95"))
    out += md_quantile_table("A over B, by eccentricity bin",
                             s["a_over_b"]["by_eccentricity_bin"], ("p5", "median", "p95"))
    for k, tab in s["span_sensitivity"].items():
        out += md_quantile_table(f"{k}, by band", tab, ("p5", "median", "p95"))
    for k, tab in s["span_sensitivity_by_solar_bin"].items():
        out += md_quantile_table(f"{k}, by solar bin", tab, ("p5", "median", "p95"))
    out += md_quantile_table("state-based decay match: span needed (days), by band",
                             s["state_based_span_needed_days"], ("p5", "median", "p95"))
    out += ["**Windows above candidate A/m thresholds (decay match)**", "",
            "| threshold | n | by object type | by band |", "|---|---|---|---|"]
    for t, d in s["above_thresholds"]["decay_match"].items():
        out.append(f"| {t} | {d['n']} | {d['by_object_type']} | {d['by_altitude_band']} |")
    out += ["", "**Largest calibrated A/m (decay match)**", "",
            "| NORAD | type | name | perigee km | e | B* | RCS m^2 | A/m B* | k | A/m |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["largest_a2m_decay_match"]:
        out.append(f"| {r['norad_id']} | {r['object_type']} | {r['satcat_name']} | "
                   f"{r['perigee_alt_km']:.0f} | {r['eccentricity']:.4f} | {r['bstar']:.2e} | "
                   f"{fmt(r['rcs_m2'])} | {fmt(r['a2m_bstar'])} | {fmt(r['k_decay_match'])} | "
                   f"{fmt(r['a2m_decay_match'])} |")
    return [*out, ""]


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--baseline-run", type=Path, required=True)
    p.add_argument("--gravity-only-run", type=Path, required=True)
    p.add_argument("--space-weather", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    generation.check_same_checkout(REPO)
    code = generation.code_provenance(REPO)

    wman = json.loads((args.sample / "windows_manifest.json").read_text())
    if generation.file_sha256(args.sample / "windows.parquet") != wman["windows_sha256"]:
        raise SystemExit("the sample's windows file is not the one its manifest records")
    sample = pq.read_table(args.sample / "windows.parquet")
    if set(sample.column("split").to_pylist()) != ALLOWED:
        raise SystemExit("the sample holds windows other than train")
    rows_in = sample.to_pylist()
    wins = {(r["norad_id"], r["epoch_tt_s"]) for r in rows_in}

    sys.path.insert(0, str(REPO / "scripts"))
    from breakdown_analysis import load_log  # noqa: PLC0415  (train-only log loader)

    base_log = load_log(args.baseline_run, wins)
    grav_log = load_log(args.gravity_only_run)
    if set(base_log) != wins or set(grav_log) != wins:
        raise SystemExit("the logs don't cover exactly the sample's windows")

    cfgs = configs()
    epochs = sample.column("epoch_tt_s").to_numpy()
    first = float(epochs.min() - max(LONG_SPANS_D) * DAY)
    args.out.mkdir(parents=True, exist_ok=True)
    sw = truth_prop.write_space_weather_copy(args.space_weather,
                                             args.out / "sw_orekit_area_to_mass.txt",
                                             first, float(epochs.max()))

    t_start = time.perf_counter()
    starts = sgp4_epoch_states(sample)
    short = truth_prop.fit_samples_from_elsets(sample, cfgs["decay_match"])
    long_ = truth_prop.fit_samples_from_elsets(sample, cfgs[f"decay_match_{LONG_SPANS_D[0]:g}d"])
    for i, (a, b, c) in enumerate(zip(starts, short, long_, strict=True)):
        if a.trajectory is None or not b.status.ok or not c.status.ok:
            raise SystemExit(f"window {i}: no SGP4 start or samples (the sample holds only "
                             "windows the baseline kept)")
    jobs = [(a.trajectory, b.trajectory, c.trajectory, float(r["bstar_per_earth_radii"]))
            for a, b, c, r in zip(starts, short, long_, rows_in, strict=True)]
    t_sgp4 = time.perf_counter() - t_start

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=(cfgs, sw, 2)) as pool:
        results = list(pool.map(_run, jobs, chunksize=4))
    t_cal = time.perf_counter() - t1

    out_rows = []
    for r, res in zip(rows_in, results, strict=True):
        k = (r["norad_id"], r["epoch_tt_s"])
        lg, gl = base_log[k], grav_log[k]
        row = {
            "norad_id": r["norad_id"], "epoch_tt_s": r["epoch_tt_s"], "epoch_utc": r["epoch_utc"],
            "object_type": r["object_type"], "satcat_name": r["satcat_name"],
            "rcs_m2": r["rcs_m2"], "perigee_alt_km": r["perigee_alt_km"],
            "eccentricity": r["eccentricity"], "bstar": r["bstar_per_earth_radii"],
            "altitude_band": lg["altitude_band"],
            "solar_activity_bin": lg["solar_activity_bin"],
            "eccentricity_bin": lg["eccentricity_bin"],
            "fit_rms_gravity_only_m": gl["fit_rms_m"],
        }
        for name in RULES:
            c = res[name]
            ok = "error" not in c
            row[f"k_{name}"] = c["factor"] if ok else None
            row[f"a2m_{name}"] = c["area_to_mass_m2_per_kg"] if ok else None
            row[f"error_{name}"] = None if ok else c["error"]
            row[f"wall_s_{name}"] = c["wall_s"] if ok else None
        cb = res["decay_match"]
        ca = res["density_ratio"]
        row["a2m_bstar"] = cb.get("area_to_mass_bstar_m2_per_kg")
        row["density_ratio_plain"] = ca.get("density_ratio")
        row["sgp4_decay_fit_span_km"] = cb.get("sgp4_side")
        row["truth_decay_fit_span_bstar_km"] = cb.get("truth_side")
        row["a_over_b"] = (row["k_density_ratio"] / row["k_decay_match"]
                           if row["k_density_ratio"] and row["k_decay_match"] else None)
        for d in LONG_SPANS_D:
            kk = row[f"k_decay_match_{d:g}d"]
            row[f"b{d:g}d_over_b"] = kk / row["k_decay_match"] if kk and row["k_decay_match"] \
                else None
        # order-of-magnitude span a state-based decay match would need (module docstring)
        row["state_based_span_needed_d"] = state_based_span_days(
            cb.get("sgp4_side"), cb.get("span_s"), float(r["semimajor_axis_km"]),
            gl["fit_rms_m"])
        out_rows.append(row)

    pq.write_table(pa.Table.from_pylist(out_rows), args.out / "area_to_mass.parquet",
                   compression="zstd")
    summ = summarize(out_rows)
    info = {
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": sys.argv, "code": code,
        "sample": {"path": str(args.sample.resolve()), "windows_sha256": wman["windows_sha256"]},
        "baseline_run": str(args.baseline_run.resolve()),
        "gravity_only_run": str(args.gravity_only_run.resolve()),
        "space_weather_source_sha256": generation.file_sha256(args.space_weather),
        "space_weather_copy": {"path": sw.path, "sha256": sw.sha256,
                               "range_utc": [sw.window_first_utc, sw.window_last_utc]},
        "configs": {k: dataclasses.asdict(v) for k, v in cfgs.items()},
        "workers": args.workers, "sgp4_s": t_sgp4, "calibration_s": t_cal,
    }
    (args.out / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")
    (args.out / "area_to_mass.json").write_text(json.dumps(summ, indent=1) + "\n")
    (args.out / "area_to_mass.md").write_text("\n".join(markdown(summ, info)) + "\n")
    print(f"wrote {args.out}: {len(out_rows)} windows, calibration {t_cal:.1f} s, "
          f"errors {summ['errors']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
