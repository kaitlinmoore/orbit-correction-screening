"""Tests for the SGP4-minus-truth breakdown: the sample draw, the truth variants and the split.

``scripts/breakdown_sample.py`` (allocation, stratified draw, the B* = 0 copy),
``config/truth_variants/`` (each differs from ``config/truth.toml`` only where its name
says), and ``scripts/breakdown_analysis.py`` (the frame change, both splits and their
checks, statistics, the train-only loader). All inputs are synthetic and built here,
so every expected value is known independently of the code under test.
"""

import dataclasses
import hashlib
import importlib
import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from orbit_correction import residuals, truth_prop

from .conftest import REPO

sys.path.insert(0, str(REPO / "scripts"))
SAMPLE = importlib.import_module("breakdown_sample")
ANALYSIS = importlib.import_module("breakdown_analysis")

VARIANTS = REPO / "config" / "truth_variants"
#: The fields each variant may change (status always: it names the variant), against
#: ``drag_bstar.toml``: config/truth.toml with the B* area-to-mass rule, the truth every
#: variant was made from (config/truth.toml's rule changed on 2026-11-29).
EXPECTED_CHANGES = {
    "no_drag": {"atmosphere": "none"},
    "low_order_no_drag": {"zonal_degree": 4, "atmosphere": "none"},
    "low_order_drag": {"zonal_degree": 4},
    # calibrated drag (exploratory): the area-to-mass rule and, for the decay match,
    # its span (the fit span, written out)
    "drag_density_ratio": {"area_to_mass_rule": "bstar_density_ratio"},
    "drag_decay_match": {"area_to_mass_rule": "bstar_decay_match", "decay_span_s": 21600.0},
}


# --------------------------------------------------------------------------------------
# Truth variants
# --------------------------------------------------------------------------------------


def _changed(base_path, name) -> dict:
    base = dataclasses.asdict(truth_prop.load_truth_config(base_path))
    var = dataclasses.asdict(truth_prop.load_truth_config(VARIANTS / f"{name}.toml"))
    changed = {k: var[k] for k in base if var[k] != base[k]}
    assert changed.pop("status").startswith(f"truth variant {name}")
    return changed


@pytest.mark.parametrize("name", sorted(EXPECTED_CHANGES))
def test_variant_differs_from_bstar_truth_only_where_named(name):
    assert _changed(VARIANTS / "drag_bstar.toml", name) == EXPECTED_CHANGES[name]
    var = truth_prop.load_truth_config(VARIANTS / f"{name}.toml")
    # the fitted start is the configured one in every variant
    assert var.start_rule == truth_prop.FIT_START_RULE
    assert var.fit_span_s == truth_prop.load_truth_config().fit_span_s


def test_bstar_variant_is_truth_with_the_bstar_rule():
    # the comparison rule: config/truth.toml with only the area-to-mass rule changed (the
    # decay span is the configured rule's own setting, which the B* rule ignores)
    assert _changed(truth_prop.CONFIG_PATH, "drag_bstar") == {
        "area_to_mass_rule": "bstar", "decay_span_s": None}
    assert truth_prop.load_truth_config().area_to_mass_rule == "bstar_decay_match_rev"


def test_density_ratio_variant_is_rule_a_beside_the_configured_truth():
    # config/truth.toml used the density-ratio rule from 2026-11-29 to 2026-12-01; since
    # then it differs from that variant in the rule and its span only
    assert _changed(truth_prop.CONFIG_PATH, "drag_density_ratio") == {
        "area_to_mass_rule": "bstar_density_ratio", "decay_span_s": None}


#: truth_settings_sha256 of the calibrated-drag measurement runs (their run plans,
#: 2026-11-29): the variant files still parse to exactly those settings.
RUN_TRUTH_SETTINGS_SHA256 = {
    "drag_density_ratio": "9e536bd563cfe765093cd6a42e73c55032e393b911111a8e71b1299350a7f98e",
    "drag_decay_match": "d63cffb87034451d4315ff9c479a44923b88dffcd7d24f943ba3535cfd8939f2",
}


@pytest.mark.parametrize("name", sorted(RUN_TRUTH_SETTINGS_SHA256))
def test_calibrated_variants_reproduce_their_runs_settings(name):
    cfg = truth_prop.load_truth_config(VARIANTS / f"{name}.toml")
    text = json.dumps(dataclasses.asdict(cfg), sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest() == RUN_TRUTH_SETTINGS_SHA256[name]


def test_breakdown_variants_name_the_bstar_rule():
    # they reproduce runs made under the B* rule, so they name it rather than inherit it
    for name in ("no_drag", "low_order_no_drag", "low_order_drag"):
        text = (VARIANTS / f"{name}.toml").read_text()
        assert 'area_to_mass_rule = "bstar"' in text, name


def test_every_variant_file_is_tested():
    assert {p.stem for p in VARIANTS.glob("*.toml")} == {*EXPECTED_CHANGES, "drag_bstar"}


# --------------------------------------------------------------------------------------
# Sample draw
# --------------------------------------------------------------------------------------


def test_allocate_equal_when_cells_are_large():
    out = SAMPLE.allocate({"a": 50, "b": 50, "c": 50}, 30)
    assert out == {"a": 10, "b": 10, "c": 10}


def test_allocate_water_fills_small_cells():
    # c can give only 2; its shortfall is spread over a and b
    out = SAMPLE.allocate({"a": 50, "b": 50, "c": 2, "d": 0}, 30)
    assert out["c"] == 2 and out["d"] == 0
    assert out["a"] + out["b"] == 28 and abs(out["a"] - out["b"]) <= 1


def test_allocate_remainder_and_limits():
    out = SAMPLE.allocate({"b": 10, "a": 10, "c": 10}, 4)
    assert sum(out.values()) == 4 and out == {"a": 2, "b": 1, "c": 1}  # sorted order
    assert SAMPLE.allocate({"a": 3, "b": 1}, 100) == {"a": 3, "b": 1}
    assert SAMPLE.allocate({"a": 3}, 0) == {"a": 0}
    with pytest.raises(ValueError):
        SAMPLE.allocate({"a": 3}, -1)


def _windows(n_per_cell, cells, shared_objects=False):
    keys, cell, obj = [], [], []
    for ci, c in enumerate(cells):
        for j in range(n_per_cell):
            keys.append(f"{ci}:{j}")
            cell.append(c)
            obj.append(j if shared_objects else 1000 * ci + j)
    return keys, cell, obj


def test_stratified_pick_meets_allocation_and_is_seeded():
    keys, cell, obj = _windows(20, ["x", "y", "z"])
    idx, alloc = SAMPLE.stratified_pick(keys, cell, obj, 9, seed=7)
    assert alloc == {"x": 3, "y": 3, "z": 3}
    got = {c: sum(cell[i] == c for i in idx) for c in "xyz"}
    assert got == alloc
    idx2, _ = SAMPLE.stratified_pick(keys, cell, obj, 9, seed=7)
    np.testing.assert_array_equal(idx, idx2)
    idx3, _ = SAMPLE.stratified_pick(keys, cell, obj, 9, seed=8)
    assert set(idx3.tolist()) != set(idx.tolist())


def test_stratified_pick_takes_smallest_draws_in_a_cell():
    # distinct objects: within a cell the windows with the smallest seeded draws win
    keys, cell, obj = _windows(20, ["x", "y"])
    idx, _ = SAMPLE.stratified_pick(keys, cell, obj, 6, seed=3)
    d = SAMPLE.generation._draws(3, SAMPLE.SALT, keys)
    for c in "xy":
        members = [i for i in range(len(keys)) if cell[i] == c]
        want = sorted(members, key=lambda i: d[i])[:3]
        assert sorted(i for i in idx if cell[i] == c) == sorted(want)
    # returned in draw order
    assert list(d[idx]) == sorted(d[idx])


def test_stratified_pick_spreads_objects_and_still_fills_cells():
    # every cell holds the same five objects: 10 windows fit on distinct objects only
    # up to five, after which cells are filled with objects already drawn
    keys, cell, obj = _windows(5, ["x", "y"], shared_objects=True)
    idx, alloc = SAMPLE.stratified_pick(keys, cell, obj, 6, seed=1)
    assert len(idx) == 6 and alloc == {"x": 3, "y": 3}
    assert len({obj[i] for i in idx}) == 5
    idx, _ = SAMPLE.stratified_pick(keys, cell, obj, 4, seed=1)
    assert len({obj[i] for i in idx}) == 4  # distinct while it can be


def test_with_bstar_zero_changes_only_bstar():
    t = pa.table({"norad_id": [1, 2], "bstar_per_earth_radii": [1e-4, 2e-5],
                  "eccentricity": [0.01, 0.002]})
    z = SAMPLE.with_bstar_zero(t)
    assert z.column("bstar_per_earth_radii").to_pylist() == [0.0, 0.0]
    assert z.schema == t.schema
    for c in ("norad_id", "eccentricity"):
        assert z.column(c).equals(t.column(c))


# --------------------------------------------------------------------------------------
# Frames and the split
# --------------------------------------------------------------------------------------

MU = 398600.4418


def _orbit(a_km, inc, raan, u0, t, ecc_like=0.0):
    """Positions and velocities of a circular orbit (plus a small radial wobble)."""
    n = np.sqrt(MU / a_km**3)
    u = u0 + n * t
    r = a_km * (1 + ecc_like * np.cos(u))
    p = np.array([np.cos(raan), np.sin(raan), 0.0])
    q = np.array([-np.sin(raan) * np.cos(inc), np.cos(raan) * np.cos(inc), np.sin(inc)])
    pos = r[:, None] * (np.cos(u)[:, None] * p + np.sin(u)[:, None] * q)
    vel = np.gradient(pos, t, axis=0)
    return pos, vel


T_GRID = np.linspace(60.0, 7 * 86400.0, 400)


def test_to_common_frame_equals_direct_measurement():
    # S and S0 differ (S0 slightly higher, so it falls behind), P is a third orbit;
    # P measured against S0, rebuilt, then measured against S, must equal P against S
    rs, vs = _orbit(6778.0, 0.9, 0.3, 0.0, T_GRID)
    r0, v0 = _orbit(6779.5, 0.9, 0.3, 0.0, T_GRID)
    rp, _ = _orbit(6777.2, 0.9005, 0.3002, 0.0001, T_GRID, ecc_like=1e-4)
    via = ANALYSIS.to_common_frame(rs, vs, r0, v0, residuals.rtn_from_window(r0, v0, rp))
    direct = residuals.rtn_from_window(rs, vs, rp)
    np.testing.assert_allclose(via, direct, rtol=0, atol=1e-8)
    # and the along-track difference grows over the window, so unwrapping is exercised
    assert abs(direct[-1, 1]) > 100.0


def test_split_parts_close_exactly_and_identities_hold():
    rng = np.random.default_rng(0)
    b, nd, lo, lod, rs0, r36, r4, lo0 = (rng.normal(size=(50, 3)) * s for s in
                                         (100, 90, 80, 85, 70, 60, 55, 54))
    p = ANALYSIS.split_parts(b, nd, lo, lod, rs0, r36, r4, lo0)
    np.testing.assert_allclose(p["closure_as_specified"], 0, atol=1e-12)
    np.testing.assert_allclose(p["closure_gravity_only"], 0, atol=1e-12)
    # the as-specified low-order part = gravity theory + SGP4's own drag + fit absorption
    np.testing.assert_allclose(
        p["sgp4_vs_low_order"],
        p["sgp4_gravity_vs_j2j4"] + p["sgp4_own_drag"] + p["fit_absorption_j2j4"], atol=1e-12)
    # drag-model difference = SGP4's own drag + truth's drag effect
    np.testing.assert_allclose(p["drag_model_difference"],
                               p["sgp4_own_drag"] + p["truth_drag"], atol=1e-12)
    np.testing.assert_allclose(p["sgp4_gravity_vs_zonal36"],
                               p["sgp4_gravity_vs_j2j4"] + p["higher_zonals"], atol=1e-12)
    np.testing.assert_allclose(p["sgp4_bstar0_vs_truth"], b - rs0, atol=0)
    np.testing.assert_allclose(p["interaction"], (b - nd) - (lod - lo), atol=0)
    np.testing.assert_allclose(p["frame_effect"], (r4 - rs0) - lo0, atol=0)


def test_split_parts_on_a_case_with_known_parts():
    # build residuals from chosen coordinates c(.) of each point in one frame:
    # residual(X) = c(S) - c(X) with c(S) = 0
    c = {"Tf": np.array([[-50.0, -900.0, 1.0]]), "T36": np.array([[-1.0, -2.0, 0.5]]),
         "T4": np.array([[-1.2, -2.5, 0.4]]), "T4d": np.array([[-50.1, -900.4, 0.9]]),
         "S0": np.array([[-40.0, -1500.0, 0.0]]), "T36p": np.array([[-41.0, -1501.0, 0.5]]),
         "T4p": np.array([[-41.1, -1501.6, 0.45]])}
    res = {k: -v for k, v in c.items()}
    p = ANALYSIS.split_parts(res["Tf"], res["T36"], res["T4"], res["T4d"], res["S0"],
                             res["T36p"], res["T4p"], res["T4p"] - res["S0"])
    np.testing.assert_allclose(p["sgp4_own_drag"], [[40.0, 1500.0, 0.0]])
    np.testing.assert_allclose(p["sgp4_gravity_vs_j2j4"], [[1.1, 1.6, -0.45]], atol=1e-12)
    np.testing.assert_allclose(p["higher_zonals"], [[-0.1, -0.6, -0.05]], atol=1e-12)
    np.testing.assert_allclose(p["frame_effect"], 0.0, atol=1e-12)
    # drag effect under zonals 36: (50, 900, -1) - (1, 2, -0.5) = (49, 898, -0.5);
    # under J2-J4: (50.1, 900.4, -0.9) - (1.2, 2.5, -0.4) = (48.9, 897.9, -0.5)
    np.testing.assert_allclose(p["interaction"], [[0.1, 0.1, 0.0]], atol=1e-12)


# --------------------------------------------------------------------------------------
# Statistics and loading
# --------------------------------------------------------------------------------------


def test_comp_stats():
    s = ANALYSIS.comp_stats(np.array([-3.0, 1.0, 2.0]))
    assert s["n"] == 3 and s["med_abs"] == 2.0 and s["med_signed"] == 1.0
    assert s["p95_abs"] == pytest.approx(np.percentile([3.0, 1.0, 2.0], 95))
    assert ANALYSIS.comp_stats(np.array([]))["med_abs"] is None


def test_dominance_and_cancellation():
    names = ("a", "b")
    parts = {"a": np.array([[3.0, 0, 0], [0.5, 0, 0]]), "b": np.array([[1.0, 0, 0],
                                                                        [-2.0, 0, 0]])}
    parts["baseline"] = parts["a"] + parts["b"]
    dt = np.array([10.0, 10.0])
    out = ANALYSIS.dominance(parts, names, {}, dt, {"h": 10.0})["all"]["all"]["h"]
    assert out["largest_share"] == {"a": 0.5, "b": 0.5}
    # ratios: |4| / 4 = 1 and |-1.5| / 2.5 = 0.6 -> median 0.8
    assert out["cancellation_ratio_median"] == pytest.approx(0.8)


def _rows(split, n=3):
    return pa.table({
        "norad_id": pa.array([5] * n, pa.int64()),
        "start_epoch_tt_s": [1.0] * n, "dt_s": [60.0 * (i + 1) for i in range(n)][::-1],
        "split": [split] * n, "altitude_band": ["250-400"] * n,
        "solar_activity_bin": ["<90"] * n,
        "target_r_km": [0.1] * n, "target_t_km": [0.2] * n, "target_n_km": [0.3] * n,
    })


def test_load_rows_sorts_and_refuses_other_roles(tmp_path):
    good = tmp_path / "good"
    good.mkdir()
    pq.write_table(_rows("train"), good / "chunk_00000.parquet")
    t = ANALYSIS.load_rows(good)
    assert t.column("dt_s").to_pylist() == [60.0, 120.0, 180.0]
    bad = tmp_path / "bad"
    bad.mkdir()
    pq.write_table(_rows("dev"), bad / "chunk_00000.parquet")
    with pytest.raises(SystemExit, match="train only"):
        ANALYSIS.load_rows(bad)


def test_load_rows_restricts_to_sample_windows(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    t = pa.concat_tables([_rows("train"), _rows("train").set_column(
        0, "norad_id", pa.array([6, 6, 6], pa.int64()))])
    pq.write_table(t, d / "chunk_00000.parquet")
    got = ANALYSIS.load_rows(d, {(6, 1.0)})
    assert set(got.column("norad_id").to_pylist()) == {6} and got.num_rows == 3
