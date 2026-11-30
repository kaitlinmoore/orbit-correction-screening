"""Development metrics on constructed errors with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from orbit_correction import evaluation as E


def _es(errors_by_window, *, name="dev_time", ids=None, blocks=None, bands=None,
        dt=(60.0, 3600.0, 86400.0, 604800.0)):
    """An EvalSet whose targets are the given T errors (R = N = 0), predictions zero."""
    w = len(errors_by_window)
    tgt = np.zeros((w, len(dt), 3))
    tgt[:, :, 1] = np.asarray(errors_by_window, dtype=float)[:, None]
    return E.EvalSet(
        name=name,
        norad_id=np.asarray(ids if ids is not None else np.arange(w) + 1),
        altitude_band=np.asarray(bands if bands is not None else ["400-600"] * w),
        solar_activity_bin=np.asarray(["<90"] * w),
        eccentricity_bin=np.asarray(["<0.001"] * w),
        time_block=np.asarray(blocks if blocks is not None else ["rise"] * w),
        targets=tgt, dt_s=np.asarray(dt))


def test_errors_are_absolute_components_and_curvilinear_norm():
    y = np.array([[[3.0, 4.0, 12.0]]])
    p = np.array([[[0.0, 0.0, 0.0]]])
    np.testing.assert_allclose(E.residual_errors(y, p)[0, 0], [3, 4, 12, 13, 0])
    np.testing.assert_allclose(E.residual_errors(y, y)[0, 0], 0.0)
    # a correction that overshoots makes the window worse than SGP4
    np.testing.assert_allclose(E.residual_errors(y, 3 * y)[0, 0], [6, 8, 24, 26, 1])
    with pytest.raises(ValueError):
        E.residual_errors(y, p[..., :2])


def test_weighted_quantiles_match_the_unweighted_estimator():
    rng = np.random.default_rng(0)
    v = rng.standard_normal(101)
    for q in (0.5, 0.95, 0.1, 1.0):
        got = E.weighted_quantiles(v, np.ones((1, v.size)), q)[0]
        assert got == E.quantile(v, q)
    # integer weights are the same as repeating values
    w = rng.integers(0, 4, size=(5, v.size))
    for b in range(5):
        assert E.weighted_quantiles(v, w[b:b + 1], 0.5)[0] == E.quantile(np.repeat(v, w[b]), 0.5)


def test_median_of_an_even_count_is_the_lower_middle_value():
    assert E.quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.5) == 2.0


def test_object_bootstrap_weights_move_whole_objects():
    ids = np.array([5, 5, 5, 7, 9, 9])
    w = E.object_bootstrap_weights(ids, 200, seed=1)
    assert w.shape == (200, ids.size)
    for row in w:
        assert row[0] == row[1] == row[2] and row[4] == row[5]
        assert row[0] + row[3] + row[4] == 3  # three objects drawn per resample
    np.testing.assert_array_equal(w, E.object_bootstrap_weights(ids, 200, seed=1))


def test_horizon_indices_pick_the_nearest_grid_point():
    grid = np.array([60.0, 3610.0, 85584.0, 260064.0, 604800.0])
    assert E.horizon_indices(grid) == {"1 h": 1, "1 d": 2, "3 d": 3, "7 d": 4}


def test_evaluate_values_block_mean_and_seeds():
    # block "rise": T errors 1..5 (median 3); block "minimum": 10, 20, 30 (median 20)
    errs = [1, 2, 3, 4, 5, 10, 20, 30]
    blocks = ["rise"] * 5 + ["minimum"] * 3
    es = _es(errs, blocks=blocks)
    zero = np.zeros_like(es.targets)
    rows = E.evaluate(es, [zero], model="zero", n_boot=50)
    pick = {r["scope"]: r for r in E.select(rows, stratum_kind="all", horizon="1 d",
                                             statistic="median_norm")}
    assert pick["all"]["value"] == 4.0  # lower middle of 8 values
    assert pick["block:rise"]["value"] == 3.0
    assert pick["block:minimum"]["value"] == 20.0
    assert pick["block_mean"]["value"] == 11.5
    assert pick["all"]["n_windows"] == 8 and pick["all"]["n_objects"] == 8
    # two seeds: the value is the seed mean, the spread their sample sd
    half = zero.copy()
    half[:, :, 1] = es.targets[:, :, 1] / 2  # errors halved
    rows2 = E.evaluate(es, [zero, half], model="m", n_boot=50)
    r = E.select(rows2, scope="block:rise", stratum_kind="all", horizon="1 d",
                 statistic="median_norm")[0]
    assert r["value"] == pytest.approx((3.0 + 1.5) / 2)
    assert r["seed_sd"] == pytest.approx(np.std([3.0, 1.5], ddof=1))
    assert r["n_seeds"] == 2


def test_bootstrap_interval_brackets_and_collapses_on_constant_errors():
    rng = np.random.default_rng(3)
    es = _es(np.abs(rng.standard_normal(300)) + 1, name="dev", blocks=[""] * 300)
    rows = E.evaluate(es, [np.zeros_like(es.targets)], model="z", n_boot=300, seed=2)
    r = E.select(rows, scope="all", stratum_kind="all", horizon="7 d",
                 statistic="median_norm")[0]
    assert r["ci_lo"] <= r["value"] <= r["ci_hi"] and r["ci_lo"] < r["ci_hi"]
    assert not E.select(rows, scope="block_mean")  # dev has no blocks
    const = _es([2.0] * 20, name="dev", blocks=[""] * 20)
    rc = E.select(E.evaluate(const, [np.zeros_like(const.targets)], model="z", n_boot=50),
                  scope="all", stratum_kind="all", horizon="7 d", statistic="p95_norm")[0]
    assert rc["ci_lo"] == rc["ci_hi"] == rc["value"] == 2.0


def test_bootstrap_by_object_is_wider_than_by_window_when_objects_cluster():
    # 10 objects with 20 identical windows each: by object, the effective sample is 10
    vals = np.repeat(np.arange(10, dtype=float) + 1, 20)
    ids = np.repeat(np.arange(10) + 1, 20)
    es = _es(vals, ids=ids, name="dev", blocks=[""] * vals.size)
    by_obj = E.select(E.evaluate(es, [np.zeros_like(es.targets)], model="z", n_boot=400),
                      scope="all", stratum_kind="all", horizon="1 h",
                      statistic="median_norm")[0]
    es_w = _es(vals, ids=np.arange(vals.size) + 1, name="dev", blocks=[""] * vals.size)
    by_win = E.select(E.evaluate(es_w, [np.zeros_like(es_w.targets)], model="z", n_boot=400),
                      scope="all", stratum_kind="all", horizon="1 h",
                      statistic="median_norm")[0]
    assert by_obj["ci_hi"] - by_obj["ci_lo"] > by_win["ci_hi"] - by_win["ci_lo"]


def test_strata_split_the_windows():
    es = _es([1, 2, 3, 100, 200], bands=["400-600"] * 3 + ["250-400"] * 2)
    rows = E.evaluate(es, [np.zeros_like(es.targets)], model="z", n_boot=20)
    got = {r["stratum"]: r["value"] for r in E.select(
        rows, scope="all", stratum_kind="altitude_band", horizon="7 d", statistic="median_norm")}
    assert got == {"400-600": 2.0, "250-400": 100.0}


def test_horizon_curves_average_blocks():
    es = _es([1, 3, 10, 30], blocks=["rise", "rise", "minimum", "minimum"])
    c = E.horizon_curves(es, [np.zeros_like(es.targets)], model="z", kind="all")[0]
    assert c["value"] == [pytest.approx((1 + 10) / 2)] * 4


def test_markdown_table_has_a_row_per_stratum_and_horizon():
    es = _es([1, 2, 3])
    rows = E.evaluate(es, [np.zeros_like(es.targets)], model="z", n_boot=20)
    md = E.markdown_table(rows, models=["z"], set_name="dev_time", scope="block_mean",
                          kind="all")
    assert md.count("\n") == 1 + 4  # header rule + 4 horizons


def test_paired_ratio_of_halved_errors_is_one_half_on_every_draw():
    rng = np.random.default_rng(5)
    es = _es(np.abs(rng.standard_normal(40)) + 0.1,
             blocks=["rise"] * 20 + ["minimum"] * 20)
    zero = np.zeros_like(es.targets)
    half = zero.copy()
    half[:, :, 1] = es.targets[:, :, 1] / 2
    rows = E.compare(es, [zero], [half], n_boot=100, kinds=("all",))
    assert len(rows) == 4 and all(r["scope"] == "block_mean" for r in rows)
    for r in rows:
        assert r["ratio"] == pytest.approx(0.5)
        assert r["ci_lo"] == pytest.approx(0.5) and r["ci_hi"] == pytest.approx(0.5)


def test_share_worse_and_max():
    es = _es([1.0, 2.0, 3.0, 4.0], name="dev", blocks=[""] * 4)
    pred = np.zeros_like(es.targets)
    pred[0, :, 1] = 5.0  # window 0: error |1 - 5| = 4 > 1, worse
    pred[1, :, 1] = 1.0  # window 1: error 1 < 2, better
    rows = E.evaluate(es, [pred], model="m", n_boot=50)
    pick = {r["statistic"]: r for r in E.select(rows, scope="all", stratum_kind="all",
                                                 horizon="7 d")}
    assert pick["share_worse"]["value"] == 0.25
    assert 0.0 <= pick["share_worse"]["ci_lo"] <= 0.25 <= pick["share_worse"]["ci_hi"] <= 1.0
    assert pick["max_norm"]["value"] == 4.0


def test_block_mean_over_the_blocks_that_hold_a_stratum():
    es = _es([1, 2, 10, 20], blocks=["rise", "rise", "minimum", "minimum"],
             bands=["400-600", "250-400", "400-600", "400-600"])
    rows = E.evaluate(es, [np.zeros_like(es.targets)], model="z", n_boot=20)
    low = E.select(rows, scope="block_mean", stratum_kind="altitude_band", stratum="250-400",
                   horizon="7 d", statistic="median_norm")[0]
    assert low["value"] == 2.0 and low["n_blocks"] == 1
    mid = E.select(rows, scope="block_mean", stratum_kind="altitude_band", stratum="400-600",
                   horizon="7 d", statistic="median_norm")[0]
    assert mid["value"] == (1 + 10) / 2 and mid["n_blocks"] == 2
    md = E.markdown_table(rows, models=["z"], set_name="dev_time", scope="block_mean",
                          kind="altitude_band")
    assert "(1 blocks)" in md
