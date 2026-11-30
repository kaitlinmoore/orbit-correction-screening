"""Baselines, the plain MLP, and the rule that model code never touches the JVM.

Tests that need PyTorch carry the ``model`` marker and are skipped on a sync without the
``model`` group; the PhysicsNeMo GPU smoke test also needs CUDA (``gpu``).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from orbit_correction import baselines as B
from orbit_correction import dataset as D
from orbit_correction import evaluation as E
from orbit_correction import types as T
from tests import residual_run_factory as F

REPO = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="needs the model group (torch)")


@pytest.fixture
def run(tmp_path):
    return F.write_run(tmp_path / "synthetic_run", n_train=15, n_dev=5, n_dev_time=5)


@pytest.fixture
def data(run):
    return D.load_residual_run(run.run_dir)


def test_zero_correction_leaves_sgp4_error(data):
    pred = data.predict(B.ZeroCorrection())
    np.testing.assert_array_equal(pred, 0.0)
    err = E.residual_errors(data.targets, pred)
    np.testing.assert_allclose(err[..., 1], np.abs(data.targets[..., 1]))


def test_baselines_declare_headline_inputs_only():
    T.check_headline_feature_columns(B.ZeroCorrection())
    T.check_headline_feature_columns(B.ConstantAlongTrackDrift())
    assert set(B.ConstantAlongTrackDrift().feature_columns) <= set(T.HEADLINE_MODEL_INPUTS)
    assert B.NetworkCorrection.feature_columns == T.HEADLINE_MODEL_INPUTS


def test_constant_drift_recovers_a_known_rate_per_stratum(tmp_path):
    # factory windows i have T = 1e-5 (1 + i % 3) dt; one stratum per window when every
    # window has its own band/solar/ecc cell, so fit on one rate per stratum
    r = F.write_run(tmp_path / "drift", n_train=15, n_dev=5, n_dev_time=5)
    data = D.load_residual_run(r.run_dir)
    train = data.only("train")
    m = B.ConstantAlongTrackDrift("band_solar_ecc").fit(train)
    keys = m._keys(train.static_column("mean_motion_rev_per_day"),
                   train.static_column("eccentricity"),
                   train.static_column("asof_f107_obs_trailing81_sfu"))
    for k in np.unique(keys, axis=0):
        members = np.all(keys == k, axis=1)
        want = [r.rates_km_s[int(i)] for i in train.window_index[members]]
        if len(set(want)) == 1:  # a single true rate in the cell is recovered exactly
            assert m.rates_km_s[tuple(int(x) for x in k)] == pytest.approx(want[0], rel=1e-12)
        else:  # otherwise the least-squares rate is their mean (equal dt grids)
            assert m.rates_km_s[tuple(int(x) for x in k)] == pytest.approx(np.mean(want))
    pred = train.predict(m)
    np.testing.assert_array_equal(pred[..., [0, 2]], 0.0)


def test_median_drift_is_robust_to_one_huge_window(tmp_path):
    r = F.write_run(tmp_path / "tail", n_train=15, n_dev=5, n_dev_time=5)
    data = D.load_residual_run(r.run_dir)
    train = data.only("train")
    train.targets[0, :, 1] *= 1e4  # one window with an enormous along-track residual
    ls = B.ConstantAlongTrackDrift("band", fit_rule="lstsq").fit(train)
    med = B.ConstantAlongTrackDrift("band", fit_rule="median").fit(train)
    keys = ls._keys(train.static_column("mean_motion_rev_per_day"),
                    train.static_column("eccentricity"),
                    train.static_column("asof_f107_obs_trailing81_sfu"))
    k0 = tuple(int(x) for x in keys[0])
    members = np.all(keys == keys[0], axis=1)
    own = np.array([r.rates_km_s[int(i)] for i in train.window_index[members]])
    own[train.window_index[members] == train.window_index[0]] *= 1e4
    assert members.sum() >= 3
    assert ls.rates_km_s[k0] > 100 * np.sort(own)[-2]  # the pooled rate follows the outlier
    assert med.rates_km_s[k0] == pytest.approx(E.quantile(own, 0.5))  # the median doesn't
    with pytest.raises(ValueError):
        B.ConstantAlongTrackDrift(fit_rule="mean")


def test_constant_drift_by_band_and_its_fallback(data):
    train = data.only("train")
    band = B.ConstantAlongTrackDrift("band").fit(train)
    full = B.ConstantAlongTrackDrift("band_solar_ecc").fit(train)
    full.rates_km_s.pop(next(iter(full.rates_km_s)))  # a cell with no train windows
    pred = data.predict(full)  # falls back to the band's rate instead of failing
    assert np.all(np.isfinite(pred))
    assert set(band.rates_km_s) == {(k,) for k in band.band_rates_km_s}
    with pytest.raises(ValueError, match="train"):
        B.ConstantAlongTrackDrift().fit(data)
    full.band_rates_km_s.clear()
    full.rates_km_s.clear()
    with pytest.raises(ValueError, match="no train windows"):
        data.predict(full)


# ---- never the JVM -------------------------------------------------------------------

_BLOCKER = textwrap.dedent("""
    import sys, importlib.abc
    class _Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            root = name.split(".")[0].lower()
            if root in ("jpype", "_jpype", "orekit", "orekit_jpype", "jdk4py", "orekitdata"):
                raise ImportError("model code imported " + name)
            return None
    sys.meta_path.insert(0, _Block())
""")


def _run_blocked(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    return subprocess.run([sys.executable, "-c", _BLOCKER + textwrap.dedent(code)],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=600)


def test_training_and_evaluation_code_never_imports_orekit_or_jpype(tmp_path, run):
    code = f"""
        import runpy
        from orbit_correction import baselines, dataset, evaluation
        runpy.run_path("scripts/train_baselines.py", run_name="not_main")
        runpy.run_path("scripts/train_mlp.py", run_name="not_main")
        runpy.run_path("scripts/learning_curve.py", run_name="not_main")
        d = dataset.load_residual_run({str(run.run_dir)!r})
        tr = d.only("train")
        evaluation.evaluate(evaluation.EvalSet.from_data(d, "dev"),
                            [d.only("dev").predict(baselines.ConstantAlongTrackDrift().fit(tr))],
                            model="drift", n_boot=5)
        bad = [m for m in sys.modules if m.split(".")[0].lower() in ("jpype", "orekit")]
        assert not bad, bad
        print("clean")
    """
    res = _run_blocked(code, tmp_path)
    assert res.returncode == 0, res.stderr
    assert "clean" in res.stdout


@needs_torch
@pytest.mark.model
def test_mlp_training_script_runs_without_the_jvm(tmp_path, run):
    out = tmp_path / "models"
    code = f"""
        import sys, runpy
        sys.argv = ["train_mlp.py", "--run", {str(run.run_dir)!r}, "--out", {str(out)!r},
                    "--scalings", "asinh", "--seeds", "0", "--steps", "20", "--batch", "64",
                    "--hidden", "16", "--layers", "2", "--n-boot", "5", "--device", "cpu",
                    "--val-fraction", "0.3", "--eval-every", "5"]
        runpy.run_path("scripts/train_mlp.py", run_name="__main__")
        bad = [m for m in sys.modules if m.split(".")[0].lower() in ("jpype", "orekit")]
        assert not bad, bad
        print("clean")
    """
    res = _run_blocked(code, tmp_path)
    assert res.returncode == 0, res.stderr
    assert "clean" in res.stdout
    rec = (out / "asinh_seed0" / "record.json").read_text()
    for key in ('"plan_sha256"', '"configs_sha256"', '"code"', '"seed": 0', '"metrics"'):
        assert key in rec
    assert (out / "report.md").is_file()
    # rescoring from the saved predictions gives the clamped variant too, without training
    code = code.replace('"--steps", "20"', '"--steps", "20", "--rescore"')
    res = _run_blocked(code, tmp_path)
    assert res.returncode == 0, res.stderr
    assert "mlp_asinh_clamped" in (out / "report.md").read_text()


# ---- the plain MLP -------------------------------------------------------------------


@needs_torch
@pytest.mark.model
@pytest.mark.parametrize("scaling", list(D.TARGET_SCALINGS))
def test_plain_mlp_learns_a_drift_on_cpu(data, scaling):
    train = data.only("train")
    cfg = B.TrainConfig(hidden=32, layers=2, steps=300, batch=128, lr=3e-3, log_every=100,
                        val_fraction=0.0)
    model, log = B.fit_mlp(train, scaling, cfg, seed=0, device="cpu")
    assert log["history"][-1]["loss"] < log["history"][0]["loss"]
    assert log["train_windows"] == train.n_windows
    pred = train.predict(model)
    zero = E.residual_errors(train.targets, np.zeros_like(pred))[..., 3]
    fit = E.residual_errors(train.targets, pred)[..., 3]
    assert np.median(fit[:, -1]) < np.median(zero[:, -1])


@needs_torch
@pytest.mark.model
def test_plain_mlp_is_seeded(data):
    train = data.only("train")
    cfg = B.TrainConfig(hidden=8, layers=1, steps=20, batch=32, log_every=10, val_fraction=0.3,
                        eval_every=5)
    a = train.predict(B.fit_mlp(train, "raw_km", cfg, seed=3, device="cpu")[0])
    b = train.predict(B.fit_mlp(train, "raw_km", cfg, seed=3, device="cpu")[0])
    c = train.predict(B.fit_mlp(train, "raw_km", cfg, seed=4, device="cpu")[0])
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@needs_torch
@pytest.mark.model
def test_early_stopping_holds_out_train_objects_and_keeps_the_best_checkpoint(tmp_path):
    r = F.write_run(tmp_path / "es", n_train=40, n_dev=3, n_dev_time=3)
    train = D.load_residual_run(r.run_dir).only("train")
    cfg = B.TrainConfig(hidden=16, layers=2, steps=400, batch=64, lr=3e-2, log_every=50,
                        val_fraction=0.25, eval_every=20, patience=3)
    model, log = B.fit_mlp(train, "asinh", cfg, seed=1, device="cpu")
    held = D.object_holdout(train.norad_id, 0.25, 1)
    assert log["val_windows"] == held.sum() > 0
    assert log["fit_windows"] == (~held).sum() and log["train_windows"] == train.n_windows
    assert log["stop_step"] <= cfg.steps
    if log["hit_step_cap"]:
        assert log["stop_step"] == cfg.steps
    vals = [e["val_loss"] for e in log["validation"]]
    assert log["best_val_loss"] == min(vals)
    assert log["best_step"] == log["validation"][int(np.argmin(vals))]["step"]
    if not log["hit_step_cap"]:
        assert log["stop_step"] - log["best_step"] >= cfg.patience * cfg.eval_every
    # the kept network is the best checkpoint: its validation loss is the best one
    import torch

    val = train.select(held)
    x, z, w = B._device_rows(val, model.encoder, model.scaler, D.default_band_edges(), "cpu")
    with torch.no_grad():
        got = float(torch.sum(w * torch.sum((model.net(x) - z) ** 2, dim=1)) / torch.sum(w))
    assert got == pytest.approx(log["best_val_loss"], rel=1e-5)


def test_early_stopping_objects_are_seeded_and_nested():
    ids = np.arange(1, 2001)
    m = D.object_holdout(ids, 0.1, seed=3)
    assert 150 < m.sum() < 250
    np.testing.assert_array_equal(m, D.object_holdout(ids, 0.1, seed=3))
    assert not np.array_equal(m, D.object_holdout(ids, 0.1, seed=4))
    sub = ids[::3]  # an object is held out in every subset it appears in
    np.testing.assert_array_equal(D.object_holdout(sub, 0.1, seed=3), m[::3])
    rep = np.repeat(ids[:50], 3)  # all windows of an object fall on one side
    mr = D.object_holdout(rep, 0.5, seed=0).reshape(50, 3)
    assert np.all(mr == mr[:, :1])


@needs_torch
@pytest.mark.model
def test_plain_mlp_has_no_physicsnemo_parts():
    net = B.build_plain_mlp(17, hidden=8, layers=2)
    assert all(type(m).__module__.startswith("torch.") for m in net.modules())


# ---- PhysicsNeMo on the GPU ----------------------------------------------------------


@needs_torch
@pytest.mark.model
@pytest.mark.gpu
def test_physicsnemo_fully_connected_forward_and_backward_on_the_gpu():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from physicsnemo.models.mlp.fully_connected import FullyConnected

    torch.manual_seed(0)
    net = FullyConnected(in_features=17, out_features=3, num_layers=4, layer_size=64).cuda()
    x = torch.randn(1024, 17, device="cuda")
    y = net(x)
    assert y.shape == (1024, 3) and y.device.type == "cuda"
    y.pow(2).mean().backward()
    grads = [p.grad for p in net.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


def test_quadratic_shape_recovers_a_known_acceleration(data):
    train = data.only("train")
    train.targets[:, :, 1] = 2e-9 * train.dt_s**2  # every window: a = 2e-9 km/s^2
    m = B.ConstantAlongTrackDrift("band", shape="quadratic").fit(train)
    assert all(v == pytest.approx(2e-9, rel=1e-12) for v in m.rates_km_s.values())
    np.testing.assert_allclose(train.predict(m)[..., 1], train.targets[..., 1], rtol=1e-12)
    assert "rates_km_per_day2" in m.state()


@needs_torch
@pytest.mark.model
def test_early_stopping_stops_on_a_plateau_before_the_cap(tmp_path):
    # a learning rate of zero never improves: stop after `patience` evaluations
    r = F.write_run(tmp_path / "flat", n_train=40, n_dev=3, n_dev_time=3)
    train = D.load_residual_run(r.run_dir).only("train")
    cfg = B.TrainConfig(hidden=8, layers=1, steps=10000, batch=32, lr=0.0, lr_final=0.0,
                        log_every=10, val_fraction=0.25, eval_every=10, patience=4)
    _, log = B.fit_mlp(train, "raw_km", cfg, seed=0, device="cpu")
    assert not log["hit_step_cap"]
    assert log["best_step"] == 10 and log["stop_step"] == 10 * (1 + cfg.patience)


def test_clamp_to_the_train_range(data):
    train = data.only("train")
    lo, hi = B.target_range(train)
    y = train.targets.reshape(-1, 3)
    np.testing.assert_array_equal(lo, y.min(axis=0))
    pred = np.array([[1e9, -1e9, 0.0]])
    np.testing.assert_array_equal(B.clamp_rtn(pred, lo, hi)[0], [hi[0], lo[1], 0.0])
    with pytest.raises(ValueError):
        B.target_range(data)
