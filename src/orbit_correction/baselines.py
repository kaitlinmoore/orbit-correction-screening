"""Baselines a learned correction has to beat, and the plain network used to compare scalings.

Three baselines (planning package section 5), each a
:class:`~orbit_correction.types.CorrectionModel` that reads only headline inputs:

* :class:`ZeroCorrection`: predicts no residual, so its error is SGP4's own.
* :class:`ConstantAlongTrackDrift`: SGP4 plus a constant along-track drift rate,
  ``T_hat = c_g * dt`` with R and N left at zero, one rate per stratum ``g`` fitted on
  train by least squares. It exists so a learned model isn't credited for removing a
  drift any one-number-per-group fit removes. The proposed form is one rate per
  altitude band x solar-activity bin x eccentricity bin (the reporting strata, 60
  cells, every one computable from the inputs); ``strata="band"`` gives one rate per
  band, for comparison. A cell with no train window falls back to its band's rate.
  ``fit_rule="lstsq"`` pools the stratum's train rows (the mean-like rate a squared
  loss gives); ``fit_rule="median"`` takes the median over the stratum's train windows of each
  window's own least-squares rate (robust to the heavy tail of large residuals).
  ``shape="quadratic"`` replaces the rate by a constant along-track acceleration,
  ``T_hat = a_g * dt^2`` (the shape a constant mean-motion error from drag gives); it
  is not the planning package's constant drift rate and is reported only as evidence
  for choosing the form. The form is an open decision.
* A **plain PyTorch MLP** (:func:`build_plain_mlp`, :class:`NetworkCorrection`,
  :func:`train_network`): fully connected layers with SiLU, written directly in
  ``torch.nn``, with none of PhysicsNeMo's features. The same training loop takes any
  ``torch.nn.Module`` mapping 17 encoded inputs to 3 outputs, so the PhysicsNeMo model
  can be trained by it unchanged.

PyTorch is imported only inside the functions that need it, so this module (and the
two non-network baselines) works on a default sync without the ``model`` group. No
code path here imports Orekit or JPype.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa

from orbit_correction import dataset as D
from orbit_correction import types as T


def _col(table: pa.Table, name: str) -> np.ndarray:
    return table.column(name).to_numpy(zero_copy_only=False).astype(np.float64)


class ZeroCorrection:
    """No correction: the corrected position is the SGP4 position."""

    feature_columns: tuple[str, ...] = ("dt_s",)  # read only for the row count

    def predict_rtn_km(self, features: pa.Table) -> np.ndarray:
        return np.zeros((features.num_rows, 3), dtype=np.float64)


@dataclass
class ConstantAlongTrackDrift:
    """SGP4 plus a constant along-track drift rate per stratum (module docstring).

    Attributes:
        strata: ``"band_solar_ecc"`` (proposed) or ``"band"``.
        fit_rule: ``"lstsq"`` (pooled rows) or ``"median"`` (median of per-window rates).
        shape: ``"linear"`` (``T = c dt``, the drift rate) or ``"quadratic"`` (``T = a dt^2``).
            For ``quadratic`` the "rates" below are accelerations, km/s^2.
        band_edges_km, solar_edges_sfu, ecc_edges: bin edges (residual and generation
            configs), applied to the inputs.
        rates_km_s: fitted rate per stratum key, km/s.
        band_rates_km_s: fitted rate per band (fallback).
        counts: train windows per stratum key.
    """

    strata: str = "band_solar_ecc"
    fit_rule: str = "lstsq"
    shape: str = "linear"
    band_edges_km: tuple[float, ...] = ()
    solar_edges_sfu: tuple[float, ...] = ()
    ecc_edges: tuple[float, ...] = ()
    rates_km_s: dict[tuple[int, ...], float] = field(default_factory=dict)
    band_rates_km_s: dict[int, float] = field(default_factory=dict)
    counts: dict[tuple[int, ...], int] = field(default_factory=dict)

    feature_columns: tuple[str, ...] = ("dt_s", "mean_motion_rev_per_day", "eccentricity",
                                        "asof_f107_obs_trailing81_sfu")

    def __post_init__(self) -> None:
        if self.strata not in ("band_solar_ecc", "band"):
            raise ValueError("strata must be 'band_solar_ecc' or 'band'")
        if self.fit_rule not in ("lstsq", "median"):
            raise ValueError("fit_rule must be 'lstsq' or 'median'")
        if self.shape not in ("linear", "quadratic"):
            raise ValueError("shape must be 'linear' or 'quadratic'")
        if not self.band_edges_km:
            from orbit_correction import generation
            from orbit_correction.residuals import load_residual_config

            rc = load_residual_config(D.CONFIG_DIR / "residuals.toml")
            gc = generation.load_generation_config(D.CONFIG_DIR / "generation.toml")
            self.band_edges_km = tuple(rc.altitude_edges_km)
            self.solar_edges_sfu = tuple(rc.solar_edges_sfu)
            self.ecc_edges = tuple(gc.eccentricity_edges)

    def _keys(self, n: np.ndarray, e: np.ndarray, f81: np.ndarray) -> np.ndarray:
        band = D.altitude_band_index(n, e, self.band_edges_km)
        if self.strata == "band":
            return band[:, None]
        return np.stack([band, D.bin_index(f81, self.solar_edges_sfu),
                         D.bin_index(e, self.ecc_edges)], axis=1)

    def fit(self, train: D.ResidualData) -> ConstantAlongTrackDrift:
        """Rate per stratum from train windows.

        ``lstsq``: ``c = sum(w T g) / sum(w g^2)`` over the stratum's rows, with
        ``g = dt`` (linear) or ``dt^2`` (quadratic). ``median``: the (window-weighted)
        median over the stratum's windows of each window's ``sum(T g) / sum(g^2)``.
        """
        if train.n_windows == 0 or np.any(train.split != "train"):
            raise ValueError("fit on train windows only")
        keys = self._keys(train.static_column("mean_motion_rev_per_day"),
                          train.static_column("eccentricity"),
                          train.static_column("asof_f107_obs_trailing81_sfu"))
        g = self._basis(train.dt_s)
        num = train.weight * (train.targets[:, :, 1] @ g)  # (W,)
        den = train.weight * float(g @ g)
        own = num / den  # each window's least-squares rate

        def rate(m: np.ndarray) -> float:
            if self.fit_rule == "lstsq":
                return float(num[m].sum() / den[m].sum())
            return D._weighted_median(own[m], train.weight[m])

        self.rates_km_s, self.counts, self.band_rates_km_s = {}, {}, {}
        for k in np.unique(keys, axis=0):
            m = np.all(keys == k, axis=1)
            key = tuple(int(x) for x in k)
            self.rates_km_s[key] = rate(m)
            self.counts[key] = int(m.sum())
        for b in np.unique(keys[:, 0]):
            self.band_rates_km_s[int(b)] = rate(keys[:, 0] == b)
        return self

    def predict_rtn_km(self, features: pa.Table) -> np.ndarray:
        keys = self._keys(_col(features, "mean_motion_rev_per_day"),
                          _col(features, "eccentricity"),
                          _col(features, "asof_f107_obs_trailing81_sfu"))
        uk, inv = np.unique(keys, axis=0, return_inverse=True)
        rate_u = []
        for k in uk:
            key = tuple(int(x) for x in k)
            if key in self.rates_km_s:
                rate_u.append(self.rates_km_s[key])
            elif key[0] in self.band_rates_km_s:
                rate_u.append(self.band_rates_km_s[key[0]])
            else:
                raise ValueError(f"no train windows in altitude band {key[0]}")
        rate = np.asarray(rate_u)[inv.ravel()]
        out = np.zeros((features.num_rows, 3), dtype=np.float64)
        out[:, 1] = rate * self._basis(_col(features, "dt_s"))
        return out

    def _basis(self, dt_s: np.ndarray) -> np.ndarray:
        return dt_s if self.shape == "linear" else dt_s**2

    def state(self) -> dict[str, Any]:
        per_day = 86400.0 if self.shape == "linear" else 86400.0**2
        unit = "km_per_day" if self.shape == "linear" else "km_per_day2"
        return {"strata": self.strata, "fit_rule": self.fit_rule, "shape": self.shape,
                f"rates_{unit}": {"/".join(map(str, k)): v * per_day
                                  for k, v in sorted(self.rates_km_s.items())},
                f"band_rates_{unit}": {str(k): v * per_day
                                       for k, v in sorted(self.band_rates_km_s.items())},
                "train_windows": {"/".join(map(str, k)): v for k, v in sorted(self.counts.items())}}


# --------------------------------------------------------------------------------------
# The plain network
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """Training settings for the plain MLP (exploratory values, logged with every run).

    A fixed budget of optimizer steps, no early stopping, so no checkpoint is chosen on
    a development set: the development numbers are of the last step.
    """

    hidden: int = 256
    layers: int = 4
    lr: float = 1e-3
    lr_final: float = 1e-5
    steps: int = 20000
    batch: int = 16384
    weight_decay: float = 0.0
    log_every: int = 1000

    def record(self) -> dict[str, Any]:
        return asdict(self)


def build_plain_mlp(n_in: int, n_out: int = 3, *, hidden: int = 256, layers: int = 4):
    """``layers`` hidden layers of ``hidden`` units with SiLU, then a linear output."""
    import torch

    mods: list[torch.nn.Module] = []
    width = n_in
    for _ in range(layers):
        mods += [torch.nn.Linear(width, hidden), torch.nn.SiLU()]
        width = hidden
    mods.append(torch.nn.Linear(width, n_out))
    return torch.nn.Sequential(*mods)


class NetworkCorrection:
    """A trained network as a :class:`~orbit_correction.types.CorrectionModel`.

    Reads the 13 headline inputs, encodes them (:class:`~orbit_correction.dataset.FeatureEncoder`),
    runs the network and maps its output back to km with the target scaler. The scaler's
    altitude band is recomputed from the inputs.
    """

    feature_columns: tuple[str, ...] = T.HEADLINE_MODEL_INPUTS

    def __init__(self, net, encoder: D.FeatureEncoder, scaler: D.TargetScaler,
                 band_edges_km, device: str = "cpu", batch: int = 1 << 16) -> None:
        self.net, self.encoder, self.scaler = net, encoder, scaler
        self.band_edges_km = tuple(band_edges_km)
        self.device, self.batch = device, batch

    def predict_rtn_km(self, features: pa.Table) -> np.ndarray:
        import torch

        cols = {c: _col(features, c) for c in self.feature_columns}
        x = self.encoder.transform(cols)
        band = D.altitude_band_index(cols["mean_motion_rev_per_day"], cols["eccentricity"],
                                     self.band_edges_km)
        out = np.empty((features.num_rows, 3), dtype=np.float64)
        self.net.eval()
        with torch.no_grad():
            for i in range(0, features.num_rows, self.batch):
                xb = torch.as_tensor(x[i:i + self.batch], dtype=torch.float32, device=self.device)
                out[i:i + self.batch] = self.net(xb).double().cpu().numpy()
        return self.scaler.inverse(out, cols["dt_s"], band)


def train_network(net, train: D.ResidualData, encoder: D.FeatureEncoder,
                  scaler: D.TargetScaler, cfg: TrainConfig, *, seed: int,
                  device: str = "cuda", band_edges_km=None) -> tuple[NetworkCorrection, dict]:
    """Fit ``net`` on train windows with MSE in the scaler's space; return the model and log.

    The encoder and scaler must already be fitted on ``train``. Rows are drawn uniformly
    with replacement (weighted loss by window weight), Adam with a cosine learning-rate
    decay from ``lr`` to ``lr_final`` over ``steps``. All train rows live on the device.

    Returns:
        ``(model, history)``: history holds the loss every ``log_every`` steps, the
        wall time and the device.
    """
    import torch

    if np.any(train.split != "train"):
        raise ValueError("train on train windows only")
    band_edges_km = tuple(band_edges_km or D.default_band_edges())
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    cols = D.rows_of(train)
    band = D.altitude_band_index(cols["mean_motion_rev_per_day"], cols["eccentricity"],
                                 band_edges_km)
    x = torch.as_tensor(encoder.transform(cols), dtype=torch.float32, device=device)
    z = torch.as_tensor(scaler.transform(train.targets.reshape(-1, 3), cols["dt_s"], band),
                        dtype=torch.float32, device=device)
    w = torch.as_tensor(np.repeat(train.weight, train.n_horizons), dtype=torch.float32,
                        device=device)
    del cols, band
    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=cfg.lr_final)
    n = x.shape[0]
    hist: list[dict[str, float]] = []
    running = torch.zeros((), device=device)
    t0 = time.perf_counter()
    net.train()
    for step in range(1, cfg.steps + 1):
        idx = torch.randint(0, n, (cfg.batch,), device=device, generator=gen)
        pred = net(x[idx])
        wb = w[idx]
        loss = torch.sum(wb * torch.sum((pred - z[idx]) ** 2, dim=1)) / torch.sum(wb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += loss.detach()
        if step % cfg.log_every == 0 or step == cfg.steps:
            k = cfg.log_every if step % cfg.log_every == 0 else step % cfg.log_every
            hist.append({"step": step, "loss": float(running) / k, "lr": sched.get_last_lr()[0]})
            running.zero_()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    if not np.isfinite(hist[-1]["loss"]):
        raise FloatingPointError(f"training diverged: final loss {hist[-1]['loss']}")
    model = NetworkCorrection(net, encoder, scaler, band_edges_km, device=device)
    return model, {"history": hist, "train_wall_s": wall, "device": device,
                   "train_rows": int(n), "train_windows": train.n_windows,
                   "n_parameters": int(sum(p.numel() for p in net.parameters()))}


def fit_mlp(train: D.ResidualData, scaling: str, cfg: TrainConfig, *, seed: int,
            device: str = "cuda", net=None) -> tuple[NetworkCorrection, dict]:
    """Fit encoder and target scaler on ``train``, then train a network on it.

    ``net`` defaults to :func:`build_plain_mlp` with ``cfg``'s width and depth; pass
    another module (17 inputs, 3 outputs) to train it with the same recipe. Returns
    the model and a log with the training history and the fitted scalings' state.
    """
    import torch

    edges = D.default_band_edges()
    torch.manual_seed(seed)  # the network's initial weights depend on the seed
    encoder = D.FeatureEncoder().fit(train)
    band_w = D.altitude_band_index(train.static_column("mean_motion_rev_per_day"),
                                   train.static_column("eccentricity"), edges)
    scaler = D.make_scaler(scaling).fit(train, band_w)
    if net is None:
        net = build_plain_mlp(encoder.n_encoded, hidden=cfg.hidden, layers=cfg.layers)
    model, log = train_network(net, train, encoder, scaler, cfg, seed=seed, device=device,
                               band_edges_km=edges)
    log.update({"scaling": scaling, "encoder": encoder.state(), "scaler": scaler.state()})
    return model, log
