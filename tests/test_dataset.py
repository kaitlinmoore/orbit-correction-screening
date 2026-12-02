"""The training loader's guards, the strata it recomputes and the fitted scalings.

Runs on synthetic runs written by ``tests/residual_run_factory.py`` (no real data).
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pyarrow.parquet as pq
import pytest

from orbit_correction import dataset as D
from orbit_correction import types as T
from tests import residual_run_factory as F


@pytest.fixture
def run(tmp_path):
    return F.write_run(tmp_path / "synthetic_run")


@pytest.fixture
def data(run):
    return D.load_residual_run(run.run_dir)


class _Declares:
    """A stand-in model that declares some columns and records what it was given."""

    def __init__(self, cols):
        self.feature_columns = tuple(cols)
        self.seen = None

    def predict_rtn_km(self, features):
        self.seen = features.column_names
        return np.zeros((features.num_rows, 3))


# ---- what a good run gives -----------------------------------------------------------


def test_loads_train_dev_and_dev_time_on_one_grid(run, data):
    assert data.n_windows == len(run.windows)
    assert data.n_horizons == F.GRID.size
    np.testing.assert_array_equal(data.dt_s, F.GRID)
    np.testing.assert_array_equal(data.window_index, np.arange(data.n_windows))
    assert data.split.tolist() == [w["label"] for w in run.windows]
    assert data.targets.shape == (data.n_windows, F.GRID.size, 3)
    for w, row in zip(run.windows, data.targets, strict=True):
        np.testing.assert_allclose(row[:, 1], run.rates_km_s[w["window_index"]] * F.GRID)
    assert data.static.shape == (data.n_windows, len(D.STATIC_INPUTS))
    np.testing.assert_array_equal(data.static_column("eccentricity"),
                                  [w["e"] for w in run.windows])


def test_dev_time_windows_carry_their_block(data):
    blocks = data.time_block[data.split == "dev_time"]
    assert set(blocks.tolist()) == {"minimum", "rise"}
    assert set(data.time_block[data.split != "dev_time"].tolist()) == {""}


def test_band_recomputed_from_the_inputs_matches_the_label(data):
    edges = D.default_band_edges()
    idx = D.altitude_band_index(data.static_column("mean_motion_rev_per_day"),
                                data.static_column("eccentricity"), edges)
    assert np.array(D.band_labels(edges))[idx].tolist() == data.altitude_band.tolist()
    assert len(set(data.altitude_band.tolist())) >= 4


# ---- run guards ----------------------------------------------------------------------


def test_refuses_a_run_pinned_to_another_splits_config(tmp_path):
    r = F.write_run(tmp_path / "old_splits", pin={"splits.toml": "0" * 64})
    with pytest.raises(D.RunRefused, match="splits.toml"):
        D.load_residual_run(r.run_dir)


def test_refuses_a_run_pinned_to_another_residual_config(tmp_path):
    r = F.write_run(tmp_path / "old_residuals", pin={"residuals.toml": "f" * 64})
    with pytest.raises(D.RunRefused, match="residuals.toml"):
        D.load_residual_run(r.run_dir)


def test_refuses_a_run_whose_plan_pins_no_split_config(tmp_path, run):
    plan_path = run.run_dir / "run_plan.json"
    plan = json.loads(plan_path.read_text())
    del plan["configs_sha256"]["splits.toml"]
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(D.RunRefused):  # the manifest's plan hash no longer matches either
        D.load_residual_run(run.run_dir)


def test_refuses_anything_under_superseded(tmp_path, run):
    moved = tmp_path / "_superseded" / "pilot"
    shutil.copytree(run.run_dir, moved)
    with pytest.raises(D.RunRefused, match="_superseded"):
        D.load_residual_run(moved)


def test_refuses_a_labeled_sensitivity_run(tmp_path):
    r = F.write_run(tmp_path / "x_dailyap", label="dailyap")
    with pytest.raises(D.RunRefused, match="dailyap"):
        D.load_residual_run(r.run_dir)


def test_refuses_a_damaged_or_missing_chunk(tmp_path, run):
    pq_path = run.run_dir / "chunk_00001.parquet"
    pq_path.write_bytes(pq_path.read_bytes() + b"\0")
    with pytest.raises(D.RunRefused, match="hash"):
        D.load_residual_run(run.run_dir)
    (run.run_dir / "chunk_00001.done.json").unlink()
    with pytest.raises(D.RunRefused, match="incomplete"):
        D.load_residual_run(run.run_dir)


def test_refuses_a_chunk_marker_of_another_plan(tmp_path, run):
    m_path = run.run_dir / "chunk_00000.done.json"
    m = json.loads(m_path.read_text())
    m["plan_sha256"] = "1" * 64
    m_path.write_text(json.dumps(m))
    with pytest.raises(D.RunRefused, match="another plan"):
        D.load_residual_run(run.run_dir)


# ---- label guards --------------------------------------------------------------------


@pytest.mark.parametrize("label", ["test", "reserved_object", "reserved_time", "excluded"])
def test_refuses_test_reserved_and_excluded_rows_before_reading_them(tmp_path, monkeypatch,
                                                                     label):
    r = F.write_run(tmp_path / f"with_{label}", relabel={3: label})
    calls = []
    real = pq.read_table

    def spy(path, *a, columns=None, **k):
        calls.append(columns)
        return real(path, *a, columns=columns, **k)

    monkeypatch.setattr(D.pq, "read_table", spy)
    with pytest.raises(D.RunRefused, match=label):
        D.load_residual_run(r.run_dir)
    assert calls and all(c == ["split"] for c in calls), "read more than labels"


def test_refuses_labels_the_current_split_code_does_not_give(tmp_path):
    # window 0 is a train object's window; written as dev it must be refused
    r = F.write_run(tmp_path / "mislabeled", relabel={0: "dev"})
    with pytest.raises(D.RunRefused, match="split label"):
        D.load_residual_run(r.run_dir)


def test_only_serves_loadable_splits(data):
    with pytest.raises(D.RunRefused):
        data.only("test")
    assert set(data.only("dev", "dev_time").split.tolist()) == {"dev", "dev_time"}


# ---- inputs through the contract -----------------------------------------------------


@pytest.mark.parametrize("col", ["elset_epoch_tt_s", "start_epoch_tt_s", "obs_ap_daily",
                                 "norad_id", "target_t_km", "altitude_band"])
def test_feature_table_refuses_non_headline_columns(data, col):
    with pytest.raises(T.ContractError):
        data.feature_table(_Declares(["dt_s", col]))


def test_model_sees_only_what_it_declares(data):
    m = _Declares(["dt_s", "eccentricity"])
    out = data.predict(m)
    assert m.seen == ["dt_s", "eccentricity"]
    assert out.shape == (data.n_windows, data.n_horizons, 3)
    t = data.feature_table(m)
    np.testing.assert_array_equal(t.column("dt_s").to_numpy()[:data.n_horizons], data.dt_s)
    np.testing.assert_array_equal(t.column("eccentricity").to_numpy()[::data.n_horizons],
                                  data.static_column("eccentricity"))


def test_model_that_reads_nothing_gets_the_row_count(data):
    m = _Declares([])
    assert data.predict(m).shape == (data.n_windows, data.n_horizons, 3)
    assert m.seen == []


# ---- the misfit flag -----------------------------------------------------------------


def test_misfit_modes(tmp_path):
    r = F.write_run(tmp_path / "misfit", misfit_windows=(1, 2))
    keep = D.load_residual_run(r.run_dir)
    assert keep.misfit_flag.tolist().count(True) == 2
    np.testing.assert_array_equal(keep.weight, 1.0)
    down = D.load_residual_run(r.run_dir, misfit="downweight", misfit_weight=0.25)
    np.testing.assert_array_equal(down.weight[down.misfit_flag], 0.25)
    np.testing.assert_array_equal(down.weight[~down.misfit_flag], 1.0)
    ex = D.load_residual_run(r.run_dir, misfit="exclude")
    assert ex.n_windows == keep.n_windows - 2 and not ex.misfit_flag.any()
    with pytest.raises(ValueError):
        D.load_residual_run(r.run_dir, misfit="drop")


# ---- scalings fitted on train --------------------------------------------------------


def test_scalings_refuse_anything_but_train(data):
    band = np.zeros(data.n_windows, dtype=int)
    with pytest.raises(ValueError, match="train"):
        D.FeatureEncoder().fit(data)
    for name in D.TARGET_SCALINGS:
        with pytest.raises(ValueError, match="train"):
            D.make_scaler(name).fit(data, band)


def _train_band(train):
    return D.altitude_band_index(train.static_column("mean_motion_rev_per_day"),
                                 train.static_column("eccentricity"), D.default_band_edges())


@pytest.mark.parametrize("name", list(D.TARGET_SCALINGS))
def test_target_scalings_round_trip(data, name):
    train = data.only("train")
    sc = D.make_scaler(name).fit(train, _train_band(train))
    rows = D.rows_of(data.only("dev"))
    band = D.altitude_band_index(rows["mean_motion_rev_per_day"], rows["eccentricity"],
                                 D.default_band_edges())
    y = data.only("dev").targets.reshape(-1, 3)
    z = sc.transform(y, rows["dt_s"], band)
    np.testing.assert_allclose(sc.inverse(z, rows["dt_s"], band), y, rtol=1e-10, atol=1e-12)


def test_band_horizon_standardises_each_cell_on_the_grid(data):
    train = data.only("train")
    band_w = _train_band(train)
    sc = D.BandHorizonStandardiser().fit(train, band_w)
    rows = D.rows_of(train)
    z = sc.transform(train.targets.reshape(-1, 3), rows["dt_s"],
                     np.repeat(band_w, train.n_horizons)).reshape(train.targets.shape)
    for b in np.unique(band_w):
        cell = z[band_w == b]
        np.testing.assert_allclose(cell.mean(axis=0), 0.0, atol=1e-9)
        sd = cell.std(axis=0)
        assert np.all((np.abs(sd - 1) < 1e-9) | (sd == 0))
    # off the grid the statistics interpolate in log dt (between neighbours)
    mid = np.sqrt(F.GRID[2] * F.GRID[3])
    mu, _ = sc._stats(np.array([mid]), np.array([band_w[0]]))
    lo, _ = sc._stats(F.GRID[2:3], np.array([band_w[0]]))
    hi, _ = sc._stats(F.GRID[3:4], np.array([band_w[0]]))
    np.testing.assert_allclose(mu, 0.5 * (lo + hi))


def test_scaling_does_not_depend_on_dev_targets(tmp_path):
    a = D.load_residual_run(F.write_run(tmp_path / "a", seed=0).run_dir)
    b = D.load_residual_run(F.write_run(tmp_path / "b", seed=0).run_dir)
    b.targets[b.split != "train"] *= 1000.0  # change only dev and dev_time targets
    for name in D.TARGET_SCALINGS:
        sa = D.make_scaler(name).fit(a.only("train"), _train_band(a.only("train")))
        sb = D.make_scaler(name).fit(b.only("train"), _train_band(b.only("train")))
        assert json.dumps(sa.state()) == json.dumps(sb.state())


def test_feature_encoder_standardises_train_rows(data):
    train = data.only("train")
    enc = D.FeatureEncoder().fit(train)
    x = enc.transform(D.rows_of(train))
    assert x.shape == (train.n_windows * train.n_horizons, enc.n_encoded)
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=1e-9)
    sd = x.std(axis=0)
    assert np.all((np.abs(sd - 1) < 1e-9) | (sd < 1e-12))


def test_angles_are_encoded_as_neighbours_across_zero(data):
    train = data.only("train")
    enc = D.FeatureEncoder().fit(train)
    rows = {k: v[:2].copy() for k, v in D.rows_of(train).items()}
    rows["raan_deg"] = np.array([359.5, 0.5])
    x = enc._encode_static(rows)
    # sin flips sign, cos is the same: the two encodings are 1 degree of arc apart
    np.testing.assert_allclose(x[0, 3:5], x[1, 3:5] * [-1, 1], atol=1e-12)
    assert np.linalg.norm(x[0, 3:5] - x[1, 3:5]) < np.deg2rad(1.0) + 1e-9


def test_nested_subsets_are_nested_and_seeded(data):
    train = data.only("train")
    s = D.nested_window_subsets(train, [3, 6, 9], seed=4)
    assert set(s[3]) <= set(s[6]) <= set(s[9])
    assert [len(v) for v in s.values()] == [3, 6, 9]
    again = D.nested_window_subsets(train.select(np.arange(train.n_windows)[::-1]), [3], 4)
    np.testing.assert_array_equal(np.sort(train.window_index[s[3]]),
                                  np.sort(train.select(np.arange(train.n_windows)[::-1])
                                          .window_index[again[3]]))
    with pytest.raises(ValueError):
        D.nested_window_subsets(train, [train.n_windows + 1], 0)


# ---- the prediction clip -------------------------------------------------------------


def _bands(d: D.ResidualData) -> np.ndarray:
    return D.altitude_band_index(d.static_column("mean_motion_rev_per_day"),
                                 d.static_column("eccentricity"), D.default_band_edges())


def test_default_scaling_and_clip():
    assert D.DEFAULT_SCALING == "asinh" and D.DEFAULT_SCALING in D.TARGET_SCALINGS
    assert D.DEFAULT_CLIP == "global" and D.DEFAULT_CLIP in D.CLIP_GRANULARITIES
    with pytest.raises(ValueError):
        D.TargetClip("per_window")


def test_clips_are_fitted_on_train_only(data):
    for g in D.CLIP_GRANULARITIES:
        with pytest.raises(ValueError):
            D.TargetClip(g).fit(data, _bands(data))


def test_global_clip_is_the_train_range_per_component(data):
    train = data.only("train")
    clip = D.TargetClip("global").fit(train, _bands(train))
    y = train.targets.reshape(-1, 3)
    np.testing.assert_array_equal(clip.lo, y.min(axis=0))
    np.testing.assert_array_equal(clip.hi, y.max(axis=0))
    pred = np.array([[1e9, -1e9, 0.0], [-1e9, 1e9, 1e-4]])
    got = clip.apply(pred, np.array([60.0, 1e7]), np.array([0, 99]))  # any dt, any band
    np.testing.assert_array_equal(got, np.clip(pred, y.min(axis=0), y.max(axis=0)))


def test_band_horizon_clip_is_the_cell_range_on_the_grid(data):
    train = data.only("train")
    band = _bands(train)
    clip = D.TargetClip("band_horizon").fit(train, band)
    big = np.full((1, 3), 1e9)
    for b in np.unique(band):
        yb = train.targets[band == b]  # (w, H, 3)
        for h, dt in enumerate(train.dt_s):
            lo, hi = clip.bounds(np.array([dt]), np.array([b]))
            np.testing.assert_allclose(lo[0], yb[:, h].min(axis=0), rtol=1e-12, atol=0)
            np.testing.assert_allclose(hi[0], yb[:, h].max(axis=0), rtol=1e-12, atol=0)
            np.testing.assert_allclose(clip.apply(big, np.array([dt]), np.array([b]))[0],
                                       yb[:, h].max(axis=0), rtol=1e-12)


def test_band_horizon_clip_works_at_any_dt(data):
    train = data.only("train")
    band = _bands(train)
    clip = D.TargetClip("band_horizon").fit(train, band)
    b = int(band[0])
    g = train.dt_s
    # between two grid horizons: linear in log dt between the two cells' bounds
    mid = np.sqrt(g[3] * g[4])
    lo3, hi3 = clip.bounds(g[3:4], np.array([b]))
    lo4, hi4 = clip.bounds(g[4:5], np.array([b]))
    lo, hi = clip.bounds(np.array([mid]), np.array([b]))
    np.testing.assert_allclose(hi[0], 0.5 * (hi3[0] + hi4[0]), rtol=1e-12)
    np.testing.assert_allclose(lo[0], 0.5 * (lo3[0] + lo4[0]), rtol=1e-12)
    # at 0 and beyond the last horizon: the end cells
    lo0, hi0 = clip.bounds(np.array([0.0, 30.0]), np.array([b, b]))
    np.testing.assert_array_equal(hi0, np.vstack([clip.bounds(g[:1], np.array([b]))[1]] * 2))
    lo9, hi9 = clip.bounds(np.array([1e7]), np.array([b]))
    np.testing.assert_array_equal(hi9, clip.bounds(g[-1:], np.array([b]))[1])
    assert np.all(np.isfinite(lo0)) and np.all(np.isfinite(lo9))


def test_band_horizon_clip_falls_back_to_the_global_range_for_a_band_without_train(data):
    train = data.only("train")
    band = _bands(train)
    clip = D.TargetClip("band_horizon").fit(train, band)
    absent = [b for b in range(int(band.max()) + 3) if b not in set(band.tolist())]
    lo, hi = clip.bounds(np.full(len(absent), 3600.0), np.array(absent))
    np.testing.assert_array_equal(lo, np.broadcast_to(clip.lo, lo.shape))
    np.testing.assert_array_equal(hi, np.broadcast_to(clip.hi, hi.shape))


def test_clip_on_windows_matches_rows(data):
    train = data.only("train")
    clip = D.TargetClip("band_horizon").fit(train, _bands(train))
    dev = data.only("dev")
    pred = np.random.default_rng(0).normal(scale=1e3, size=dev.targets.shape)
    rows = clip.apply(pred.reshape(-1, 3), np.tile(dev.dt_s, dev.n_windows),
                      np.repeat(_bands(dev), dev.n_horizons))
    np.testing.assert_array_equal(clip.apply_windows(dev, pred), rows.reshape(pred.shape))
