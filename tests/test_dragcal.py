"""Tests for the calibrated-drag scripts' deterministic pieces.

``scripts/dragcal_area_to_mass.py`` (the rule configurations, the state-based span
formula, the summary quantiles) and ``scripts/dragcal_analysis.py`` (the drag ratio, the
B* = 0 comparison, the solar-bin spread). Inputs are synthetic and built here; the
calibration itself is tested in ``tests/test_truth_prop.py``.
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
