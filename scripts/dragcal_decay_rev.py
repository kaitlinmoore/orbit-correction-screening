"""The one-revolution decay match beside rule A, on the breakdown sample (exploratory).

    uv run --group datagen python scripts/dragcal_decay_rev.py \\
        --sample data/derived/breakdown/windows \\
        --space-weather data/raw/celestrak/SW-All.txt \\
        --rule-a-run data/derived/dragcal/runs/drag_density_ratio_rerun \\
        --new-run data/derived/dragcal/runs/drag_decay_match_rev_exact \\
        --earlier-rule-a-run data/derived/dragcal/runs/drag_density_ratio \\
        --out data/derived/dragcal/decay_rev_exact --workers 16

Compares the configured area-to-mass rule, ``bstar_decay_match_rev`` (``config/truth.toml``:
SGP4's own mean semimajor-axis decay over exactly the last revolution before the epoch
against truth's Gauss-integral decay over the same revolution), with rule A,
``bstar_density_ratio`` (``config/truth_variants/drag_density_ratio.toml``: SGP4's
power-law density along SGP4's osculating states against NRLMSISE-00 over the same
revolution), on every window of the stratified train-role sample:

1. **Factors.** k under both rules, with the same function the truth worker calls
   (``truth_prop.calibrate_area_to_mass``) on the same SGP4 samples; k_new / k_A by
   altitude band and eccentricity bin (e < 0.001, 0.001-0.005, 0.005-0.02, >= 0.02).
   Two checks of the new rule's inputs: its SGP4 side (SGP4's mean decay read from the
   ``sgp4`` library) against SGP4's analytic rate at the epoch from sgp4init's drag
   coefficients (``truth_prop.sgp4_epoch_decay_rate_km_s``, -2 a0 C1, written out
   independently) times the span; and the discretisation, k on the configured 60 s
   samples plus SGP4's state one period before the epoch against k on 721 samples
   spanning exactly one period.
2. **Decay** (skipped with ``--skip-decay``). For each window and rule, a fresh one-day
   truth run as configured (fitted start, calibrated A/m) and a drag-free twin from
   truth's own epoch state. The difference of their osculating semimajor axes is truth's
   drag decay; SGP4's mean semimajor axis over the same times (the library, after the
   epoch: this checks the rule, it never sets a factor) is SGP4's. Primary estimator,
   at whole periods P (one SGP4 mean-motion period, the calibration's span): at 2 and 4
   revolutions, truth's decay over SGP4's at exactly 2P and 4P after the epoch (both
   orbits have made the same number of perigee passes, whatever the phase of perigee at
   the epoch); at 1 day, the ratio of the two decays averaged over the last whole
   revolution within the day, [(N - 1) P, N P] with N = floor(1 day / P) (the average
   takes out the twice-per-revolution J2 term that the twin difference carries once
   truth and twin drift apart along track). Exact times n P are added to the output grid.
   Secondary, labelled ``slope``: the ratio of least-squares slopes through the epoch
   over 2P, 4P and N P on the 60 s grid. For eccentric orbits it depends on where
   perigee falls after the epoch (truth's drag arrives in steps at perigee, SGP4's mean
   decay is a ramp), so it is kept for comparison with the earlier tables, not as the
   measure. Each window's first-perigee phase after the epoch is recorded, and both
   estimators are tabulated by its tercile for e >= 0.02.
3. **Targets.** The 7-day (and 1-day) |T| by band and eccentricity bin under both rules,
   from two generation runs of this sample made with ``scripts/generate_residuals.py``
   (``--rule-a-run`` with ``--truth-config config/truth_variants/drag_density_ratio.toml``,
   ``--new-run`` with the configured truth), and how far the targets move between them.
   With ``--earlier-rule-a-run``, the rule-A rerun against the rule-A run of 2026-11-29
   (reproduction from the variant file).

**Train role only**: the sample and both runs' logs are refused if they hold any other
split label. Writes ``decay_rev.parquet`` (one row per window), ``decay_rev.json``,
``decay_rev.md`` and ``run_info.json`` into ``--out``.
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

from orbit_correction import generation, residuals, truth_prop
from orbit_correction.cheap_prop import satrecs_from_elsets, sgp4_epoch_states
from orbit_correction.types import Trajectory

REPO = Path(__file__).resolve().parents[1]
VARIANTS = REPO / "config" / "truth_variants"
ALLOWED = {"train"}
DAY = 86400.0
#: The two rules compared: name -> truth config file.
RULE_FILES = {"rule_a": VARIANTS / "drag_density_ratio.toml",
              "decay_rev": truth_prop.CONFIG_PATH}
#: Eccentricity bins of the comparison (the generation log's bins).
ECC_BINS = ("<0.001", "0.001-0.005", "0.005-0.02", ">=0.02")
#: Samples over exactly one period for the discretisation check.
EXACT_SAMPLES = 721
#: The decay check's output step and length.
DECAY_STEP_S = 60.0
DECAY_HORIZON_S = DAY
#: The decay check's horizons: label -> number of whole periods (None: the whole
#: periods within DECAY_HORIZON_S).
DECAY_HORIZONS = {"2rev": 2, "4rev": 4, "1d": None}
#: Paired bootstrap of the change in median |T| between the rules: resamples and seed.
BOOTSTRAP_N = 20000
BOOTSTRAP_SEED = 20261201
#: First-perigee phase terciles for the estimator comparison (e >= 0.02).
PHASE_TERCILES = ((0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0))
#: Target horizons reported: the grid horizons nearest these (the grid's nearest to 1 day
#: is 85,584 s).
TARGET_HORIZONS_D = (1.0, 7.0)
MU_TRUTH_M3_S2 = 3.986004415e14  # EIGEN-6S GM: osculating a of truth states


def ecc_bin(e: float) -> str:
    if e < 0.001:
        return ECC_BINS[0]
    if e < 0.005:
        return ECC_BINS[1]
    if e < 0.02:
        return ECC_BINS[2]
    return ECC_BINS[3]


def configs() -> dict[str, truth_prop.TruthConfig]:
    cfgs = {name: truth_prop.load_truth_config(p) for name, p in RULE_FILES.items()}
    assert cfgs["rule_a"].area_to_mass_rule == truth_prop.DENSITY_RATIO_AREA_TO_MASS_RULE
    assert cfgs["decay_rev"].area_to_mass_rule == truth_prop.DECAY_MATCH_REV_AREA_TO_MASS_RULE
    return cfgs


def exact_period_cfg(cfg: truth_prop.TruthConfig, period_s: float) -> truth_prop.TruthConfig:
    """``cfg`` with samples every period/720 over exactly one period (the span a hair
    longer, so rounding in the sample count can't drop the first sample)."""
    return dataclasses.replace(cfg, fit_span_s=period_s * (1.0 + 1e-12),
                               fit_step_s=period_s / (EXACT_SAMPLES - 1))


def sma_m(r_km: np.ndarray, v_km_s: np.ndarray) -> np.ndarray:
    """Osculating semimajor axis (m) of GCRF states under truth's GM."""
    r = r_km * 1000.0
    v = v_km_s * 1000.0
    return 1.0 / (2.0 / np.linalg.norm(r, axis=1) - np.einsum("ij,ij->i", v, v) / MU_TRUTH_M3_S2)


def slope_ratio(truth_da_m: np.ndarray, sgp4_da_m: np.ndarray, dt_s: np.ndarray,
                span_s: float) -> float:
    """Truth's drag decay over SGP4's, as the ratio of least-squares slopes through the
    epoch over ``[0, span]``. The secondary estimator: for eccentric orbits truth's decay
    is a staircase with steps at perigee and SGP4's a ramp, so the ratio depends on
    where perigee falls after the epoch (up to about +-12% at 2 revolutions)."""
    m = dt_s <= span_s + 1e-6
    st = float(np.sum(truth_da_m[m] * dt_s[m]) / np.sum(dt_s[m] ** 2))
    ss = float(np.sum(sgp4_da_m[m] * dt_s[m]) / np.sum(dt_s[m] ** 2))
    return st / ss


def n_periods(label: str, period_s: float) -> int:
    """Whole periods of a decay horizon (``DECAY_HORIZONS``)."""
    n = DECAY_HORIZONS[label]
    return int(DECAY_HORIZON_S // period_s) if n is None else n


def regular_times() -> np.ndarray:
    """The decay check's 60 s grid after the epoch (s), to DECAY_HORIZON_S."""
    return DECAY_STEP_S * np.arange(int(DECAY_HORIZON_S / DECAY_STEP_S) + 1)


def decay_times(period_s: float) -> np.ndarray:
    """The decay check's times after the epoch (s): the 60 s grid plus every whole
    period within DECAY_HORIZON_S, strictly increasing."""
    whole = period_s * np.arange(1, int(DECAY_HORIZON_S // period_s) + 1)
    return np.union1d(regular_times(), whole)


def _index_of(t_s: np.ndarray, x_s: float) -> int:
    i = int(np.argmin(np.abs(t_s - x_s)))
    if abs(t_s[i] - x_s) > 1e-6:
        raise ValueError(f"{x_s} s is not a time of the grid")
    return i


def whole_period_ratio(t_s: np.ndarray, truth_da_m: np.ndarray, sgp4_da_m: np.ndarray,
                       period_s: float, n: int) -> float:
    """Truth's decay over SGP4's at exactly ``n`` periods after the epoch (a grid time)."""
    i = _index_of(t_s, n * period_s)
    return float(truth_da_m[i] / sgp4_da_m[i])


def last_revolution_ratio(t_s: np.ndarray, truth_da_m: np.ndarray, sgp4_da_m: np.ndarray,
                          period_s: float, n: int) -> float:
    """Ratio of the two decays averaged over the ``n``-th revolution, [(n - 1) P, n P]
    (trapezoid over the grid times in it; both ends are grid times)."""
    lo, hi = _index_of(t_s, (n - 1) * period_s), _index_of(t_s, n * period_s)
    t = t_s[lo:hi + 1]
    return float(np.trapezoid(truth_da_m[lo:hi + 1], t)
                 / np.trapezoid(sgp4_da_m[lo:hi + 1], t))


def decay_ratios(t_s: np.ndarray, truth_da_m: np.ndarray, sgp4_da_m: np.ndarray,
                 period_s: float) -> dict[str, float]:
    """Both estimators at every horizon: ``ratio_<label>`` (whole periods: the decays at
    exactly n P for 2 and 4 revolutions, averaged over the last whole revolution for one
    day) and ``slope_<label>`` (least-squares slopes on the 60 s grid)."""
    regular = np.isin(t_s, regular_times())
    out = {}
    for label, fixed in DECAY_HORIZONS.items():
        n = n_periods(label, period_s)
        out[f"ratio_{label}"] = (
            whole_period_ratio(t_s, truth_da_m, sgp4_da_m, period_s, n) if fixed is not None
            else last_revolution_ratio(t_s, truth_da_m, sgp4_da_m, period_s, n))
        out[f"slope_{label}"] = slope_ratio(truth_da_m[regular], sgp4_da_m[regular],
                                            t_s[regular], n * period_s)
    return out


def first_perigee_phase(t_s: np.ndarray, r_km: np.ndarray, period_s: float) -> float:
    """Time of the smallest radius in the first period after the epoch, over the period
    (on the output grid; meaningful for eccentric orbits only)."""
    m = t_s <= period_s + 1e-6
    return float(t_s[m][int(np.argmin(np.linalg.norm(r_km[m], axis=1)))] / period_s)


# --------------------------------------------------------------------------------------
# Workers (spawned, one JVM each)
# --------------------------------------------------------------------------------------

_W: dict = {}


def _init(cfgs, sw_copy, apc, do_decay):
    truth_prop.start_jvm(apc)
    _W.update(cfgs=cfgs, sw=sw_copy, decay=do_decay)


def _run(job):
    init, samples, exact, bstar, dt, am_fwd_m, period_s = job
    out = {}
    t0 = float(init.t_tt_s[0])
    for name, cfg in _W["cfgs"].items():
        rec = {}
        try:
            cal = truth_prop.calibrate_area_to_mass(init, samples, bstar, cfg, _W["sw"])
            rec["cal"] = dataclasses.asdict(cal)
            if name == "decay_rev":
                ex_cfg = exact_period_cfg(cfg, period_s)
                rec["cal_exact"] = dataclasses.asdict(
                    truth_prop.calibrate_area_to_mass(init, exact, bstar, ex_cfg, _W["sw"]))
        except Exception as exc:  # noqa: BLE001  (counted per window)
            rec["error"] = f"{type(exc).__name__}: {exc}"
            out[name] = rec
            continue
        if _W["decay"]:
            try:
                res = truth_prop.propagate_truth(init, bstar, t0 + dt, cfg, _W["sw"],
                                                 fit_samples=samples)
                rec["status"] = res.status
                if res.status == "ok":
                    tr = res.trajectory
                    start = Trajectory(init.norad_id, tr.t_tt_s[:1].copy(),
                                       tr.r_gcrf_km[:1].copy(), tr.v_gcrf_km_s[:1].copy(),
                                       "sgp4")
                    free_cfg = dataclasses.replace(cfg, atmosphere="none",
                                                   start_rule="sgp4_state_direct",
                                                   area_to_mass_rule="bstar", decay_span_s=None)
                    free = truth_prop.propagate_truth(start, None, t0 + dt, free_cfg, None)
                    da = (sma_m(tr.r_gcrf_km, tr.v_gcrf_km_s)
                          - sma_m(free.trajectory.r_gcrf_km, free.trajectory.v_gcrf_km_s))
                    ds = am_fwd_m - am_fwd_m[0]
                    rec.update(decay_ratios(dt, da, ds, period_s))
                    rec["first_perigee_phase"] = first_perigee_phase(dt, tr.r_gcrf_km,
                                                                     period_s)
                    rec["truth_wall_s"] = res.wall_s
            except Exception as exc:  # noqa: BLE001
                rec["status"] = f"exception: {type(exc).__name__}: {exc}"
        out[name] = rec
    return out


# --------------------------------------------------------------------------------------
# Targets from the two generation runs
# --------------------------------------------------------------------------------------


def run_targets(run_dir: Path, wins: set, rule: str) -> dict:
    """``{(norad, epoch): {horizon_d: (R, T, N)}}`` of a run, train rows only, after
    checking its plan names ``rule``."""
    sys.path.insert(0, str(REPO / "scripts"))
    from breakdown_analysis import load_log  # noqa: PLC0415  (train-only log loader)

    plan = json.loads((run_dir / "run_plan.json").read_text())
    if plan.get("area_to_mass_rule") != rule:
        raise SystemExit(f"{run_dir}: plan's rule is {plan.get('area_to_mass_rule')!r}, "
                         f"expected {rule!r}")
    load_log(run_dir, wins)  # refuses non-train records
    t = pa.concat_tables([pq.read_table(p) for p in sorted(run_dir.glob("chunk_*.parquet"))])
    if set(t.column("split").to_pylist()) - ALLOWED:
        raise SystemExit(f"{run_dir}: rows other than train")
    out: dict = {}
    keys = zip(t.column("norad_id").to_pylist(), t.column("start_epoch_tt_s").to_pylist(),
               t.column("dt_s").to_pylist(), strict=True)
    rtn = np.column_stack([t.column(c).to_numpy() for c in
                           ("target_r_km", "target_t_km", "target_n_km")])
    for (nid, ep, dt), x in zip(keys, rtn, strict=True):
        if (nid, ep) in wins:
            out.setdefault((nid, ep), {})[float(dt)] = x
    return out


def reproduction(earlier: Path, rerun: Path, wins: set) -> dict:
    """The rule-A rerun's targets against the earlier rule-A run's, every horizon."""
    a = _targets_unchecked(earlier, wins)
    b = run_targets(rerun, wins, truth_prop.DENSITY_RATIO_AREA_TO_MASS_RULE)
    common = sorted(set(a) & set(b))
    diff = [float(np.max(np.abs(a[k][h] - b[k][h]))) for k in common for h in a[k]
            if h in b[k]]
    return {"windows_earlier": len(a), "windows_rerun": len(b), "windows_common": len(common),
            "max_abs_rtn_difference_km": max(diff) if diff else None,
            "median_abs_rtn_difference_km": float(np.median(diff)) if diff else None}


def _targets_unchecked(run_dir: Path, wins: set) -> dict:
    """As :func:`run_targets`, for a run made before plans recorded the rule (its truth
    settings are checked by tests/test_breakdown.py instead)."""
    sys.path.insert(0, str(REPO / "scripts"))
    from breakdown_analysis import load_log  # noqa: PLC0415

    load_log(run_dir, wins)
    t = pa.concat_tables([pq.read_table(p) for p in sorted(run_dir.glob("chunk_*.parquet"))])
    if set(t.column("split").to_pylist()) - ALLOWED:
        raise SystemExit(f"{run_dir}: rows other than train")
    out: dict = {}
    rtn = np.column_stack([t.column(c).to_numpy() for c in
                           ("target_r_km", "target_t_km", "target_n_km")])
    for nid, ep, dt, x in zip(t.column("norad_id").to_pylist(),
                              t.column("start_epoch_tt_s").to_pylist(),
                              t.column("dt_s").to_pylist(), rtn, strict=True):
        if (nid, ep) in wins:
            out.setdefault((nid, ep), {})[float(dt)] = x
    return out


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
            "max": float(x.max()), "mean_abs_dev_from_1": float(np.mean(np.abs(x - 1.0)))}


def grouped(rows, value, keys=("altitude_band", "eccentricity_bin")) -> dict:
    out = {"all": quantiles([r[value] for r in rows])}
    for key in keys:
        order = ECC_BINS if key == "eccentricity_bin" else sorted({r[key] for r in rows})
        out[f"by_{key}"] = {g: quantiles([r[value] for r in rows if r[key] == g])
                            for g in order if any(r[key] == g for r in rows)}
    # the low bands' eccentric windows, where rule A differs most
    out["e>=0.02, perigee below 600 km"] = quantiles(
        [r[value] for r in rows if r["eccentricity_bin"] == ">=0.02"
         and r["altitude_band"] in ("250-400", "400-600")])
    return out


def _pairs(rows, x_key, y_key, keep=lambda r: True):
    xy = [(r[x_key], r[y_key]) for r in rows if keep(r)
          and r[x_key] is not None and r[y_key] is not None
          and math.isfinite(r[x_key]) and math.isfinite(r[y_key])]
    return np.array(xy, dtype=float).reshape(-1, 2)


def gap_dependence(rows) -> dict:
    """Does the decay ratio follow the gap between the rules, x = k_A / k_new? Under a
    rule that matches SGP4's decay it shouldn't; under rule A a slope near 1 is the gap
    itself. Correlation and least-squares slope of (ratio - 1) on (x - 1), per rule,
    horizon and estimator."""
    for r in rows:
        r["_k_a_over_k_new"] = (r["k_rule_a"] / r["k_decay_rev"]
                                if r["k_rule_a"] and r["k_decay_rev"] else None)
    groups = {"all": lambda r: True,
              "e>=0.02": lambda r: r["eccentricity_bin"] == ">=0.02",
              "e>=0.02, perigee below 600 km": lambda r: r["eccentricity_bin"] == ">=0.02"
              and r["altitude_band"] in ("250-400", "400-600")}
    out = {}
    for est in ("ratio", "slope"):
        for lab in DECAY_HORIZONS:
            for n in RULE_FILES:
                for g, keep in groups.items():
                    xy = _pairs(rows, "_k_a_over_k_new", f"{est}_{lab}_{n}", keep)
                    if len(xy) < 3:
                        continue
                    out[f"{est} {lab} {n} {g}"] = {
                        "n": len(xy), "corr": float(np.corrcoef(xy[:, 0], xy[:, 1])[0, 1]),
                        "slope": float(np.polyfit(xy[:, 0] - 1, xy[:, 1] - 1, 1)[0])}
    for r in rows:
        del r["_k_a_over_k_new"]
    return out


def phase_dependence(rows) -> dict:
    """Median decay ratio by tercile of the first-perigee phase after the epoch, e >= 0.02,
    per rule, horizon and estimator (truth's drag arrives at perigee)."""
    out = {}
    for n in RULE_FILES:
        for est in ("ratio", "slope"):
            for lab in DECAY_HORIZONS:
                cells = []
                for lo, hi in PHASE_TERCILES:
                    xy = _pairs(rows, f"first_perigee_phase_{n}", f"{est}_{lab}_{n}",
                                lambda r: r["eccentricity_bin"] == ">=0.02")
                    m = (xy[:, 0] >= lo) & ((xy[:, 0] < hi) | (hi == 1.0))
                    cells.append({"phase": [lo, hi], "n": int(m.sum()),
                                  "median": float(np.median(xy[m, 1])) if m.any() else None})
                out[f"{est} {lab} {n}"] = cells
    return out


def paired_median_change(abs_t_a: np.ndarray, abs_t_new: np.ndarray, rng) -> dict:
    """Is a change in the median |T| between the rules more than sampling noise? A paired
    bootstrap (windows resampled with both rules' values together) of median(|T|_new) -
    median(|T|_A), with its 95% interval, plus the paired view: the share of windows
    whose |T| is smaller under the new rule, a two-sided sign test (normal
    approximation) and the median paired change."""
    a, b = np.asarray(abs_t_a, float), np.asarray(abs_t_new, float)
    if a.size < 3:
        return {"n": int(a.size)}
    idx = rng.integers(0, a.size, size=(BOOTSTRAP_N, a.size))
    boot = np.median(b[idx], axis=1) - np.median(a[idx], axis=1)
    d = b - a
    n_nonzero = int(np.sum(d != 0))
    return {"n": int(a.size), "median_a": float(np.median(a)), "median_new": float(np.median(b)),
            "median_change": float(np.median(b) - np.median(a)),
            "bootstrap_95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "share_smaller_under_new": float(np.mean(d < 0)),
            "sign_test_z": float((np.sum(d > 0) - n_nonzero / 2) / math.sqrt(n_nonzero / 4))
            if n_nonzero else None,
            "median_paired_change": float(np.median(d)), "mean_paired_change": float(d.mean())}


def summarize(rows: list[dict], decay: bool, targets: bool) -> dict:
    s: dict = {"n_windows": len(rows),
               "errors": {n: sum(r[f"k_{n}"] is None for r in rows) for n in RULE_FILES},
               "k_new_over_k_a": grouped(rows, "k_new_over_k_a"),
               "k_new_configured_over_exact_period": grouped(rows, "k_new_over_exact"),
               "k_a_and_k_new": {n: grouped(rows, f"k_{n}") for n in RULE_FILES},
               "sgp4_side_over_analytic": grouped(rows, "sgp4_side_over_analytic"),
               "sgp4_rate_library_over_analytic": grouped(rows, "sgp4_rate_lib_over_analytic")}
    if decay:
        s["decay_status"] = {n: {st: sum(r[f"status_{n}"] == st for r in rows)
                                 for st in sorted({str(r[f"status_{n}"]) for r in rows})}
                             for n in RULE_FILES}
        s["decay_ratio_whole_periods"] = {n: {lab: grouped(rows, f"ratio_{lab}_{n}")
                                              for lab in DECAY_HORIZONS} for n in RULE_FILES}
        s["decay_ratio_slope"] = {n: {lab: grouped(rows, f"slope_{lab}_{n}")
                                      for lab in DECAY_HORIZONS} for n in RULE_FILES}
        s["decay_ratio_against_k_gap"] = gap_dependence(rows)
        s["decay_ratio_by_first_perigee_phase"] = phase_dependence(rows)
    if targets:
        s["targets"] = {}
        for h in TARGET_HORIZONS_D:
            d = {}
            for n in RULE_FILES:
                d[f"abs_t_km_{n}"] = grouped(rows, f"abs_t_{h:g}d_{n}")
            d["abs_t_change_km"] = grouped(rows, f"abs_dt_{h:g}d")
            d["abs_t_new_minus_abs_t_a_km"] = grouped(rows, f"signed_dt_{h:g}d")
            d["abs_t_change_over_abs_t_rule_a"] = grouped(rows, f"rel_dt_{h:g}d")
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            both = [r for r in rows if r[f"abs_dt_{h:g}d"] is not None]
            d["paired_median_change_by_band"] = {
                b: paired_median_change([r[f"abs_t_{h:g}d_rule_a"] for r in both
                                         if r["altitude_band"] == b],
                                        [r[f"abs_t_{h:g}d_decay_rev"] for r in both
                                         if r["altitude_band"] == b], rng)
                for b in sorted({r["altitude_band"] for r in both})}
            s["targets"][f"{h:g}d"] = d
    return s


def fmt(x, digits=3) -> str:
    if x is None:
        return "-"
    if x == 0:
        return "0"
    if abs(x) >= 1000 or abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.{digits}g}"


def md_table(title, g, cols=("p5", "median", "p95", "min", "max"), digits=4) -> list[str]:
    out = [f"**{title}**", "", "| group | n | " + " | ".join(cols) + " |",
           "|---|---|" + "---|" * len(cols)]
    rows = [("all", g["all"])]
    rows += [(f"band {k}", v) for k, v in g.get("by_altitude_band", {}).items()]
    rows += [(f"e {k}", v) for k, v in g.get("by_eccentricity_bin", {}).items()]
    rows += [("e >= 0.02, perigee < 600 km", g["e>=0.02, perigee below 600 km"])]
    for name, q in rows:
        out.append(f"| {name} | {q.get('n', 0)} | "
                   + " | ".join(fmt(q.get(c), digits) for c in cols) + " |")
    return [*out, ""]


def markdown(s: dict, info: dict) -> list[str]:
    out = ["# One-revolution decay match beside rule A (exploratory)", "",
           f"{s['n_windows']} train-role windows. Code commit {info['code']['commit'][:12]} "
           f"(dirty: {info['code']['dirty']}). Calibration failures: {s['errors']}.", ""]
    out += md_table("k_new / k_A", s["k_new_over_k_a"])
    out += md_table("k_new on the configured 60 s samples and the span's start state / "
                    "k_new on 721 samples over exactly one period",
                    s["k_new_configured_over_exact_period"])
    out += md_table("SGP4 side (library mean decay over the span) / (analytic rate x span)",
                    s["sgp4_side_over_analytic"], digits=7)
    out += md_table("library d(am)/dt at the epoch / analytic -2 a0 C1",
                    s["sgp4_rate_library_over_analytic"], digits=7)
    for n in RULE_FILES:
        out += md_table(f"k ({n})", s["k_a_and_k_new"][n])
    if "decay_ratio_whole_periods" in s:
        out += [f"Decay-run statuses: {s['decay_status']}", ""]
        for lab in DECAY_HORIZONS:
            what = ("averaged over the last whole revolution within the day" if lab == "1d"
                    else "at exactly n periods after the epoch")
            for n in RULE_FILES:
                out += md_table(f"truth drag decay / SGP4 mean decay, {lab}, {n} ({what})",
                                s["decay_ratio_whole_periods"][n][lab],
                                ("p5", "median", "p95", "mean_abs_dev_from_1"))
        for lab in DECAY_HORIZONS:
            for n in RULE_FILES:
                out += md_table(f"secondary: least-squares slope ratio, {lab}, {n} "
                                "(depends on perigee phase for eccentric orbits)",
                                s["decay_ratio_slope"][n][lab],
                                ("p5", "median", "p95", "mean_abs_dev_from_1"))
        out += ["**Decay ratio against the gap between the rules, x = k_A / k_new** "
                "(correlation; slope of ratio - 1 on x - 1)", "",
                "| estimator, horizon, rule, group | n | corr | slope |", "|---|---|---|---|"]
        out += [f"| {k} | {v['n']} | {v['corr']:+.2f} | {v['slope']:+.2f} |"
                for k, v in s["decay_ratio_against_k_gap"].items()]
        out += ["", "**Median decay ratio by first-perigee phase tercile, e >= 0.02**", "",
                "| estimator, horizon, rule | 0-1/3 | 1/3-2/3 | 2/3-1 |", "|---|---|---|---|"]
        out += ["| " + k + " | " + " | ".join(f"{fmt(c['median'], 4)} (n {c['n']})"
                                              for c in v) + " |"
                for k, v in s["decay_ratio_by_first_perigee_phase"].items()]
        out += [""]
    if "targets" in s:
        for h, d in s["targets"].items():
            for n in RULE_FILES:
                out += md_table(f"|T| at {h} (km), {n}", d[f"abs_t_km_{n}"],
                                ("p5", "median", "p95", "max"))
            out += md_table(f"| |T|_new - |T|_A | at {h} (km)", d["abs_t_change_km"],
                            ("median", "p95", "max"))
            out += md_table(f"|T|_new - |T|_A at {h} (km, signed)",
                            d["abs_t_new_minus_abs_t_a_km"], ("p5", "median", "p95"))
            out += md_table(f"| |T|_new - |T|_A | / |T|_A at {h}",
                            d["abs_t_change_over_abs_t_rule_a"], ("median", "p95", "max"))
            out += [f"**Median |T| at {h} by band, rule A against the new rule (km): paired "
                    "bootstrap of the change, sign of the paired change**", "",
                    "| band | n | median A | median new | change | bootstrap 95% | "
                    "smaller under new | sign test z | median paired change |",
                    "|---|---|---|---|---|---|---|---|---|"]
            for b, c in d["paired_median_change_by_band"].items():
                if "median_a" not in c:
                    continue
                lo, hi = c["bootstrap_95"]
                z = "-" if c["sign_test_z"] is None else f"{c['sign_test_z']:+.2f}"
                out.append(f"| {b} | {c['n']} | {fmt(c['median_a'])} | {fmt(c['median_new'])} "
                           f"| {c['median_change']:+.3g} | {lo:+.3g} to {hi:+.3g} | "
                           f"{c['share_smaller_under_new']:.2f} | {z} | "
                           f"{c['median_paired_change']:+.3g} |")
            out += [""]
    if info.get("reproduction"):
        out += [f"Rule-A rerun against the earlier rule-A run: {info['reproduction']}", ""]
    return out


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--space-weather", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rule-a-run", type=Path)
    p.add_argument("--new-run", type=Path)
    p.add_argument("--earlier-rule-a-run", type=Path)
    p.add_argument("--skip-decay", action="store_true")
    p.add_argument("--limit", type=int)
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
    if args.limit:
        sample = sample.slice(0, args.limit)
    rows_in = sample.to_pylist()
    wins = {(r["norad_id"], r["epoch_tt_s"]) for r in rows_in}

    cfgs = configs()
    cfg_new = cfgs["decay_rev"]
    rcfg = residuals.load_residual_config()
    epochs = sample.column("epoch_tt_s").to_numpy()
    args.out.mkdir(parents=True, exist_ok=True)
    sw = truth_prop.write_space_weather_copy(
        args.space_weather, args.out / "sw_orekit_decay_rev.txt",
        float(epochs.min() - cfg_new.fit_span_s), float(epochs.max() + DECAY_HORIZON_S))

    t_start = time.perf_counter()
    starts = sgp4_epoch_states(sample)
    samples = truth_prop.fit_samples_from_elsets(sample, cfg_new)
    sats = satrecs_from_elsets(sample)
    jobs, pre = [], []
    for i, (st, sm, sat) in enumerate(zip(starts, samples, sats, strict=True)):
        if st.trajectory is None or not sm.status.ok:
            raise SystemExit(f"window {i}: no SGP4 start or samples")
        tr = sm.trajectory
        period = truth_prop.calibration_span_s(tr, cfg_new)
        ex_cfg = exact_period_cfg(cfg_new, period)
        exact = truth_prop.fit_samples_from_elsets(sample.slice(i, 1), ex_cfg)[0]
        if not exact.status.ok:
            raise SystemExit(f"window {i}: no exact-period samples")
        # SGP4's own mean a after the epoch, for the decay check only (never a factor),
        # on the 60 s grid plus every whole period
        dt = decay_times(period)
        am_fwd = np.empty(dt.size)
        for j, x in enumerate(dt):
            err, _, _ = sat.sgp4_tsince(float(x) / 60.0)
            if err:
                raise SystemExit(f"window {i}: SGP4 error {err} at +{x:.0f} s")
            am_fwd[j] = float(sat.am) * truth_prop.SGP4_EARTH_RADIUS_KM * 1000.0
        # the SGP4 side against the analytic rate (sgp4init's coefficients, transcribed),
        # over the span the calibration integrates
        rate = truth_prop.sgp4_epoch_decay_rate_km_s(sat)
        t_cal, _, _, am_cal, _ = truth_prop.calibration_span_states(
            float(st.trajectory.t_tt_s[0]), tr, cfg_new)
        side = float(am_cal[-1] - am_cal[0])
        lib = truth_prop.sgp4_mean_sma_km(sat, np.array([-30.0, 0.0]))
        pre.append({"period_s": period, "calibration_span_s": float(t_cal[-1] - t_cal[0]),
                    "sgp4_side_over_analytic": side / (rate * float(t_cal[-1] - t_cal[0])),
                    "sgp4_rate_lib_over_analytic": float(lib[1] - lib[0]) / 30.0 / rate})
        bstar = float(rows_in[i]["bstar_per_earth_radii"])
        jobs.append((st.trajectory, tr, exact.trajectory, bstar, dt, am_fwd, period))
    t_sgp4 = time.perf_counter() - t_start

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=_init,
                             initargs=(cfgs, sw, 2, not args.skip_decay)) as pool:
        results = list(pool.map(_run, jobs, chunksize=2))
    t_run = time.perf_counter() - t1

    tgt = {}
    if args.rule_a_run and args.new_run:
        tgt = {"rule_a": run_targets(args.rule_a_run, wins,
                                     truth_prop.DENSITY_RATIO_AREA_TO_MASS_RULE),
               "decay_rev": run_targets(args.new_run, wins,
                                        truth_prop.DECAY_MATCH_REV_AREA_TO_MASS_RULE)}

    out_rows = []
    for r, res, pr in zip(rows_in, results, pre, strict=True):
        row = {"norad_id": r["norad_id"], "epoch_tt_s": r["epoch_tt_s"],
               "epoch_utc": r["epoch_utc"], "object_type": r["object_type"],
               "perigee_alt_km": r["perigee_alt_km"], "eccentricity": r["eccentricity"],
               "bstar": r["bstar_per_earth_radii"],
               "altitude_band": residuals.altitude_band(r["perigee_alt_km"], rcfg),
               "eccentricity_bin": ecc_bin(float(r["eccentricity"])), **pr}
        for n in RULE_FILES:
            c = res[n]
            ok = "cal" in c
            row[f"k_{n}"] = c["cal"]["factor"] if ok else None
            row[f"a2m_{n}"] = c["cal"]["area_to_mass_m2_per_kg"] if ok else None
            row[f"error_{n}"] = c.get("error")
            row[f"status_{n}"] = c.get("status")
            for lab in DECAY_HORIZONS:
                row[f"ratio_{lab}_{n}"] = c.get(f"ratio_{lab}")
                row[f"slope_{lab}_{n}"] = c.get(f"slope_{lab}")
            row[f"first_perigee_phase_{n}"] = c.get("first_perigee_phase")
            row[f"truth_wall_s_{n}"] = c.get("truth_wall_s")
        row["k_new_over_k_a"] = (row["k_decay_rev"] / row["k_rule_a"]
                                 if row["k_decay_rev"] and row["k_rule_a"] else None)
        ex = res["decay_rev"].get("cal_exact")
        row["k_new_exact"] = ex["factor"] if ex else None
        row["k_new_over_exact"] = (row["k_decay_rev"] / ex["factor"]
                                   if ex and row["k_decay_rev"] else None)
        key = (r["norad_id"], r["epoch_tt_s"])
        for h in TARGET_HORIZONS_D:
            vals = {}
            for n in RULE_FILES:
                by_dt = tgt.get(n, {}).get(key, {})
                x = by_dt[min(by_dt, key=lambda d: abs(d - h * DAY))] if by_dt else None
                vals[n] = None if x is None else abs(float(x[1]))
                row[f"abs_t_{h:g}d_{n}"] = vals[n]
            both = vals["rule_a"] is not None and vals["decay_rev"] is not None
            row[f"abs_dt_{h:g}d"] = abs(vals["decay_rev"] - vals["rule_a"]) if both else None
            row[f"signed_dt_{h:g}d"] = vals["decay_rev"] - vals["rule_a"] if both else None
            row[f"rel_dt_{h:g}d"] = (row[f"abs_dt_{h:g}d"] / vals["rule_a"]
                                     if both and vals["rule_a"] > 0 else None)
        out_rows.append(row)

    info = {
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": sys.argv, "code": code,
        "sample": {"path": str(args.sample.resolve()), "windows_sha256": wman["windows_sha256"],
                   "limit": args.limit},
        "space_weather_source_sha256": generation.file_sha256(args.space_weather),
        "space_weather_copy": {"path": sw.path, "sha256": sw.sha256,
                               "range_utc": [sw.window_first_utc, sw.window_last_utc]},
        "configs": {k: dataclasses.asdict(v) for k, v in cfgs.items()},
        "runs": {"rule_a": str(args.rule_a_run), "decay_rev": str(args.new_run)},
        "workers": args.workers, "sgp4_s": t_sgp4, "workers_s": t_run,
    }
    if args.earlier_rule_a_run and args.rule_a_run:
        info["reproduction"] = reproduction(args.earlier_rule_a_run, args.rule_a_run, wins)
    pq.write_table(pa.Table.from_pylist(out_rows), args.out / "decay_rev.parquet",
                   compression="zstd")
    summ = summarize(out_rows, not args.skip_decay, bool(tgt))
    (args.out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    (args.out / "decay_rev.json").write_text(json.dumps(summ, indent=1) + "\n")
    (args.out / "decay_rev.md").write_text("\n".join(markdown(summ, info)) + "\n")
    print(f"wrote {args.out}: {len(out_rows)} windows, workers {t_run:.1f} s, "
          f"errors {summ['errors']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
