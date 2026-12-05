"""Tests for the calibrated-drag scripts' deterministic pieces.

``scripts/dragcal_area_to_mass.py`` (the rule configurations, the state-based span
formula, the summary quantiles), ``scripts/dragcal_analysis.py`` (the drag ratio, the
B* = 0 comparison, the solar-bin spread) and ``scripts/dragcal_decay_rev.py`` (the two
rules compared, the eccentricity bins, the slope ratio, the exact-period sampling).
Inputs are synthetic and built here; the calibration itself is tested in
``tests/test_truth_prop.py``.
"""

import importlib
import math
import sys

import numpy as np
import pytest

from orbit_correction import truth_prop

from .conftest import REPO

sys.path.insert(0, str(REPO / "scripts"))
A2M = importlib.import_module("dragcal_area_to_mass")
ANALYSIS = importlib.import_module("dragcal_analysis")
DECAY_REV = importlib.import_module("dragcal_decay_rev")
DAY = 86400.0


def test_rule_configs_are_the_variant_files_and_the_long_spans():
    cfgs = A2M.configs()
    assert set(cfgs) == set(A2M.RULES)
    assert cfgs["density_ratio"] == truth_prop.load_truth_config(
        A2M.VARIANTS / "drag_density_ratio.toml")
    assert cfgs["decay_match"] == truth_prop.load_truth_config(
        A2M.VARIANTS / "drag_decay_match.toml")
    assert cfgs["decay_match"].decay_span_s == cfgs["decay_match"].fit_span_s == 0.25 * DAY
    for d in A2M.LONG_SPANS_D:
        c = cfgs[f"decay_match_{d:g}d"]
        assert c.area_to_mass_rule == "bstar_decay_match"
        assert c.decay_span_s == d * DAY and c.fit_span_s == max(A2M.LONG_SPANS_D) * DAY
        assert c.fit_step_s == A2M.LONG_STEP_S


def test_state_based_span_matches_a_numerical_fit():
    """Build the drag drift s(t) = -(3/4) n adot t^2 over the returned span, fit a straight
    line by least squares: the RMS left equals the misfit the span was computed for."""
    a_km, decay_km, span_s, sigma = 7178.0, -0.002, 0.25 * DAY, 20.0
    tau = A2M.state_based_span_days(decay_km, span_s, a_km, sigma) * DAY
    n = math.sqrt(398600.8e9 / (a_km * 1e3) ** 3)
    adot = abs(decay_km) * 1e3 / span_s
    t = np.linspace(0.0, tau, 20001)
    s = -0.75 * n * adot * t**2
    coef = np.polyfit(t, s, 1)
    rms = np.sqrt(np.mean((s - np.polyval(coef, t)) ** 2))
    assert rms == pytest.approx(sigma, rel=1e-3)
    assert A2M.state_based_span_days(0.0, span_s, a_km, sigma) is None
    assert A2M.state_based_span_days(decay_km, span_s, a_km, None) is None


def test_quantiles_ignore_missing_values():
    q = A2M.quantiles([1.0, None, 3.0, float("nan"), 2.0])
    assert q["n"] == 3 and q["median"] == 2.0 and q["min"] == 1.0 and q["max"] == 3.0
    assert A2M.quantiles([None]) == {"n": 0}


def _parts(n=4):
    own = np.zeros((n, 3))
    own[:, 1] = [10.0, 20.0, 40.0, 80.0]
    truth = np.zeros((n, 3))
    truth[:, 1] = -0.5 * own[:, 1]  # truth moves half as far, residual sign
    base = np.zeros((n, 3))
    base[:, 1] = [1.0, 1.0, 5.0, 5.0]
    b0 = np.zeros((n, 3))
    b0[:, 1] = [2.0, 0.5, 2.0, 9.0]
    return {"sgp4_own_drag": own, "truth_drag": truth, "baseline": base,
            "sgp4_bstar0_vs_truth": b0}


def test_drag_ratio_is_one_when_truth_moves_as_sgp4_does():
    groups = {"altitude_band": np.array(["a"] * 4)}
    dt = np.full(4, 3600.0)
    hz = {"1 h": 3600.0}
    out = ANALYSIS.drag_ratio_table({"x": _parts()}, groups, dt, hz)
    assert out["x"]["a"]["1 h"]["median"] == pytest.approx(0.5)
    p = _parts()
    p["truth_drag"] = -p["sgp4_own_drag"]
    out = ANALYSIS.drag_ratio_table({"x": p}, groups, dt, hz)
    assert out["x"]["a"]["1 h"]["median"] == pytest.approx(1.0)


def test_bstar0_table_counts_where_bstar0_is_closer():
    groups = {"altitude_band": np.array(["a"] * 4)}
    out = ANALYSIS.bstar0_table({"x": _parts()}, groups, np.full(4, 60.0), {"1 m": 60.0})
    cell = out["x"]["a"]["1 m"]
    assert cell["share_bstar0_closer"] == 0.5  # windows 1 and 2 of 4
    assert cell["sgp4_T_med"] == 3.0 and cell["bstar0_T_med"] == 2.0


def test_solar_spread_is_max_over_min_of_the_bin_medians():
    def stats(v):
        return {"T": {"med_abs": v}}

    tab = {"x": {"b1, <90": {"1 d": {"baseline": stats(1.0)}},
                 "b1, 90-150": {"1 d": {"baseline": stats(4.0)}},
                 "b1, >=150": {"1 d": {"baseline": stats(2.0)}}}}
    out = ANALYSIS.solar_spread(tab, {"1 d": 86400.0}, "baseline")
    assert out["x"]["b1"]["1 d"]["spread"] == pytest.approx(4.0)
    assert out["x"]["b1"]["1 d"]["<90"] == 1.0


class _StubSpaceWeather:
    """ap = 10 before t = 0 and 40 after; F10.7 = 100 before and 160 after."""

    def observed(self, t):
        from types import SimpleNamespace

        late = t >= 0.0
        return SimpleNamespace(ap_3h_current=40.0 if late else 10.0,
                               f107_obs_prev_day_sfu=160.0 if late else 100.0)


def test_space_weather_change_is_window_mean_minus_the_span_before():
    dap, df = ANALYSIS.space_weather_change(_StubSpaceWeather(), 0.0, 7 * DAY)
    assert (dap, df) == (30.0, 60.0)
    dap, df = ANALYSIS.space_weather_change(_StubSpaceWeather(), 2 * DAY, DAY)
    assert (dap, df) == (0.0, 0.0)


def test_space_weather_dependence_finds_a_planted_correlation():
    """ap grows as t^2, so the window-minus-before change in ap grows with the epoch; m
    (mismatch over own drag) is built to grow with the epoch too, so the rank
    correlation is +1. F10.7 is constant: no correlation is defined. The median |m| is
    read back."""
    import warnings

    n = 6
    t0 = (1.0 + np.arange(n)) * DAY
    own = np.zeros((n, 3))
    own[:, 1] = 100.0
    dmd = np.zeros((n, 3))
    dmd[:, 1] = np.arange(n) * 1.0  # m = 0, 0.01, ..., 0.05

    class Quadratic:
        def observed(self, t):
            from types import SimpleNamespace

            return SimpleNamespace(ap_3h_current=(t / 3600.0) ** 2, f107_obs_prev_day_sfu=100.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the constant F10.7 input
        out = ANALYSIS.space_weather_dependence(
            {"x": {"sgp4_own_drag": own, "drag_model_difference": dmd}},
            {"altitude_band": np.array(["a"] * n)}, np.full(n, DAY), t0, {"1 d": DAY},
            Quadratic())
    cell = out["x"]["a"]["1 d"]
    assert cell["n"] == n and cell["median_abs_fraction"] == pytest.approx(0.025)
    assert cell["spearman_dap"] == pytest.approx(1.0)
    assert cell["spearman_df107"] is None or math.isnan(cell["spearman_df107"])


def test_decay_rev_compares_rule_a_with_the_configured_rule():
    cfgs = DECAY_REV.configs()
    assert cfgs["decay_rev"] == truth_prop.load_truth_config()
    assert cfgs["rule_a"] == truth_prop.load_truth_config(
        DECAY_REV.VARIANTS / "drag_density_ratio.toml")
    assert [DECAY_REV.ecc_bin(e) for e in (0.0, 0.0009999, 0.001, 0.0049, 0.005, 0.0199,
                                          0.02, 0.1)] == [
        "<0.001", "<0.001", "0.001-0.005", "0.001-0.005", "0.005-0.02", "0.005-0.02",
        ">=0.02", ">=0.02"]


def test_decay_rev_slope_ratio_and_exact_period_samples():
    dt = 60.0 * np.arange(1441)
    sgp4 = -2.0e-3 * dt                                   # m, a steady decay
    wiggle = 5.0 * np.sin(2 * np.pi * dt / 5700.0)        # once per revolution
    truth = 1.1 * sgp4 + wiggle - wiggle[0]
    assert DECAY_REV.slope_ratio(truth, sgp4, dt, 4 * 5700.0) == pytest.approx(1.1, abs=0.02)
    assert DECAY_REV.slope_ratio(1.1 * sgp4, sgp4, dt, DAY) == pytest.approx(1.1, rel=1e-12)
    cfg = DECAY_REV.configs()["decay_rev"]
    period = 5712.345
    off = truth_prop.fit_sample_offsets_s(DECAY_REV.exact_period_cfg(cfg, period))
    assert off.size == DECAY_REV.EXACT_SAMPLES and off[-1] == 0.0
    assert off[0] == pytest.approx(-period, abs=1e-6)


def test_decay_times_hold_the_60s_grid_and_every_whole_period():
    period = 5712.345
    t = DECAY_REV.decay_times(period)
    n = int(DAY // period)
    assert np.all(np.diff(t) > 0) and t[0] == 0.0 and t[-1] == DAY
    assert np.isin(DECAY_REV.regular_times(), t).all()
    assert t.size == DECAY_REV.regular_times().size + n
    for k in range(1, n + 1):
        assert np.min(np.abs(t - k * period)) == 0.0


def _staircase(t, period, phase, step_m=-10.0, width_s=1.0):
    """Truth's drag decay on an eccentric orbit, idealised: a step at each perigee pass,
    (k + phase) P after the epoch, smoothed over ``width_s``."""
    passes = (np.arange(int(DAY // period) + 2) + phase) * period
    return step_m * np.sum(0.5 * (1 + np.tanh((t[:, None] - passes[None, :]) / width_s)),
                           axis=1)


@pytest.mark.parametrize("phase", [0.1, 0.5, 0.9])
def test_whole_period_ratio_does_not_depend_on_perigee_phase(phase):
    """Truth's drag as steps at perigee, SGP4's mean decay as the ramp with the same rate:
    at exactly n periods both have n passes' worth whatever the phase, so the ratio is 1;
    the slope ratio is not (the reason it is only the secondary estimator)."""
    period = 5712.345
    t = DECAY_REV.decay_times(period)
    truth = _staircase(t, period, phase)
    sgp4 = -10.0 * t / period
    out = DECAY_REV.decay_ratios(t, truth, sgp4, period)
    assert out["ratio_2rev"] == pytest.approx(1.0, abs=1e-9)
    assert out["ratio_4rev"] == pytest.approx(1.0, abs=1e-9)


def test_slope_ratio_spread_over_phase_and_one_day_average():
    """The slope ratio's phase dependence at 2 revolutions is large (+-10% or more for
    impulsive drag); the one-day ratio averages over the last whole revolution, which
    removes a twice-per-revolution term that the value at N P alone would carry."""
    period = 5712.345
    t = DECAY_REV.decay_times(period)
    sgp4 = -10.0 * t / period
    slopes = [DECAY_REV.decay_ratios(t, _staircase(t, period, ph), sgp4, period)["slope_2rev"]
              for ph in (0.1, 0.5, 0.9)]
    # early perigee reads high, late perigee low
    assert slopes[0] > slopes[1] > slopes[2] and slopes[0] - slopes[2] > 0.2
    # uniform drag 10% above SGP4's, plus a J2-like 2u term growing as truth and twin drift
    wiggle = 50.0 * np.sin(4 * np.pi * t / period + 1.0) * t / DAY
    truth = 1.1 * sgp4 + wiggle
    out = DECAY_REV.decay_ratios(t, truth, sgp4, period)
    assert out["ratio_1d"] == pytest.approx(1.1, abs=2e-3)
    n = int(DAY // period)
    assert abs(DECAY_REV.whole_period_ratio(t, truth, sgp4, period, n) - 1.1) > 0.1
    assert DECAY_REV.last_revolution_ratio(t, 1.1 * sgp4, sgp4, period, n) == pytest.approx(
        1.1, rel=1e-12)
    with pytest.raises(ValueError, match="not a time of the grid"):
        DECAY_REV.whole_period_ratio(t, truth, sgp4, period + 1.0, 2)


def test_first_perigee_phase_is_the_smallest_radius_in_the_first_period():
    period = 5712.345
    t = DECAY_REV.decay_times(period)
    r = 7000.0 - 100.0 * np.cos(2 * np.pi * (t / period - 0.3))
    pos = np.column_stack([r, np.zeros_like(r), np.zeros_like(r)])
    assert DECAY_REV.first_perigee_phase(t, pos, period) == pytest.approx(0.3, abs=60 / period)


def test_paired_median_change_separates_a_shift_from_noise():
    rng = np.random.default_rng(1)
    a = np.abs(rng.normal(0.0, 100.0, 120))
    same = DECAY_REV.paired_median_change(a, a * (1 + rng.normal(0, 0.01, a.size)),
                                          np.random.default_rng(2))
    lo, hi = same["bootstrap_95"]
    assert lo < 0 < hi and same["n"] == 120
    shifted = DECAY_REV.paired_median_change(a, a + 20.0, np.random.default_rng(2))
    assert shifted["bootstrap_95"][0] > 0 and shifted["share_smaller_under_new"] == 0.0
    assert shifted["median_paired_change"] == pytest.approx(20.0)
    assert shifted["sign_test_z"] == pytest.approx(math.sqrt(120))
    assert DECAY_REV.paired_median_change(a[:2], a[:2], np.random.default_rng(2)) == {"n": 2}
