"""Baselines a learned correction has to beat, and the plain network used to compare scalings.

Four baselines, each a :class:`~orbit_correction.types.CorrectionModel` that reads only
headline inputs:

* :class:`ZeroCorrection`: predicts no residual, so its error is SGP4's own.
* :class:`ConstantAlongTrackDrift`: SGP4 plus a constant along-track drift rate
  (planning package section 5), ``T_hat = c_g * dt`` with R and N left at zero, one
  rate per stratum ``g`` fitted on train. It exists so a learned model isn't credited
  for removing a drift any one-number-per-group fit removes. The reported form
  (2026-12-01) is one rate per altitude band x solar-activity bin x eccentricity bin
  (the reporting strata, 60 cells, every one computable from the inputs), fitted as
  the median over the stratum's train windows of each window's own least-squares rate
  (``fit_rule="median"``, the default): closest to "a constant drift rate" and not
  dominated by the heavy tail of large residuals. A cell with no train window falls
  back to its band's rate. Kept in code for comparison: ``fit_rule="lstsq"`` pools the
  stratum's train rows (the mean-like rate a squared loss gives; on ``first_batch_v5``
  it is worse than SGP4 everywhere, so it is not reported); ``strata="band"`` gives one
  rate per band; ``shape="quadratic"`` replaces the rate by a constant along-track
  acceleration, ``T_hat = a_g * dt^2`` (the shape a constant mean-motion error from
  drag gives), reported as a labelled extra, not as the planning package's baseline.
* :class:`Sgp4ZeroBstar`: SGP4 run again with B* set to 0, taken as the truth
  estimate. Its predicted residual is SGP4 as published minus SGP4 with B* = 0, in the
  published state's curvilinear RTN frame: what the residual would be if truth had no
  drag beyond SGP4's drag-free theory. It needs no truth and no fitting; it asks
  whether a learned model does better than simply switching SGP4's drag term off.
* A **plain PyTorch MLP** (:func:`build_plain_mlp`, :class:`NetworkCorrection`,
  :func:`train_network`): fully connected layers with SiLU, written directly in
  ``torch.nn``, with none of PhysicsNeMo's features. The same training loop takes any
  ``torch.nn.Module`` mapping 17 encoded inputs to 3 outputs, so the PhysicsNeMo model
  can be trained by it unchanged. Its predictions are clipped to the train targets'
  range by default (:class:`~orbit_correction.dataset.TargetClip`).

PyTorch is imported only inside the functions that need it, so this module (and the
non-network baselines) works on a default sync without the ``model`` group. No code
path here imports Orekit or JPype.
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
        strata: ``"band_solar_ecc"`` (the reported form) or ``"band"``.
        fit_rule: ``"median"`` (median of per-window rates, the reported form) or
            ``"lstsq"`` (pooled rows).
        shape: ``"linear"`` (``T = c dt``, the drift rate) or ``"quadratic"`` (``T = a dt^2``).
            For ``quadratic`` the "rates" below are accelerations, km/s^2.
        band_edges_km, solar_edges_sfu, ecc_edges: bin edges (residual and generation
            configs), applied to the inputs.
        rates_km_s: fitted rate per stratum key, km/s.
        band_rates_km_s: fitted rate per band (fallback).
        counts: train windows per stratum key.
    """

    strata: str = "band_solar_ecc"
    fit_rule: str = "median"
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


#: The element-set inputs SGP4 propagation reads (besides ``dt_s``), in the order
#: :class:`Sgp4ZeroBstar` groups rows by.
_SGP4_ELEMENT_INPUTS = ("mean_motion_rev_per_day", "eccentricity", "inclination_deg",
                        "raan_deg", "arg_perigee_deg", "mean_anomaly_deg",
                        "bstar_per_earth_radii")

#: Any epoch serves for near-Earth SGP4 (see :class:`Sgp4ZeroBstar`); this one is fixed
#: so a prediction never depends on the date.
_NOMINAL_EPOCH_UTC = "2000-01-01T12:00:00"


class Sgp4ZeroBstar:
    """SGP4 with B* = 0 as the truth estimate: residual = SGP4 minus SGP4(B* = 0).

    For each row the element set is propagated twice to ``dt_s`` after its epoch,
    once as published and once with B* set to 0, and the prediction is the curvilinear
    RTN residual of the published state (as cheap) against the B* = 0 position (as
    truth), with :func:`orbit_correction.residuals.rtn_from_window`, the conversion the
    targets were built with. So the corrected position (the inverse applied to the
    prediction) is the B* = 0 position, and a drag case gives ``T > 0`` growing with dt
    (SGP4's drag makes the published state run ahead of the drag-free one, and
    ``T > 0`` means cheap ahead), that is a correction that moves the position back
    along track.

    Inputs: ``dt_s``, the six mean elements and B* (:data:`_SGP4_ELEMENT_INPUTS`). SGP4
    doesn't use the mean-motion derivative, so it is not read. It reads no truth, no
    target and no fitted value, so it needs no ``fit``.

    Choices:

    * **The satellite.** Built by ``cheap_prop.satrec_from_row`` (WGS-72, mode ``'i'``,
      the TLE reader's unit conversions), so it is the ``Satrec`` generation built
      from the same element values. The element-set epoch is not a headline input
      and is not needed: for near-Earth element sets (period under 225 minutes) SGP4
      uses the epoch only for the Greenwich sidereal time of the deep-space terms, so
      states at a given time since epoch don't depend on it. A fixed nominal epoch is
      used, and a deep-space element set is refused (``ValueError``). Time since epoch
      is ``dt_s / 60`` minutes, as in ``cheap_prop``.
    * **The frame.** Both states are SGP4's TEME output at the same instant. The
      curvilinear RTN residual depends only on the geometry of the cheap state and the
      truth position, so it is the same in TEME as in GCRF (where the targets were
      computed); the rotation would cost an absolute date and change nothing beyond
      rounding (``tests/test_baselines.py`` checks it against the GCRF path).
    * **Unwrapping.** ``rtn_from_window`` follows the along-track angle in time, which
      the low, high-drag band needs (beyond a quarter orbit at 7 days). Each element
      set is evaluated at 0, at every ``aux_step_s`` up to its largest ``dt_s`` and at
      the requested ``dt_s``, in time order, and the requested rows are read off, so a
      single far horizon (as in screening) gets the same value as on the full grid.
    * **Errors.** A nonzero SGP4 error code on any state used raises ``ValueError``:
      generation drops such windows, so a served window never has one.
    * An element set whose B* is already 0 gets exactly 0 (both runs are the same
      satellite; the conversion would return rounding of about 1e-12 km).
    """

    feature_columns: tuple[str, ...] = ("dt_s", *_SGP4_ELEMENT_INPUTS)

    def __init__(self, aux_step_s: float = 21600.0, chunk_elsets: int = 1024) -> None:
        self.aux_step_s = float(aux_step_s)
        self.chunk_elsets = int(chunk_elsets)

    @staticmethod
    def _satrec(el: np.ndarray, bstar: float):
        from orbit_correction.cheap_prop import satrec_from_row

        n, e, i, raan, argp, m, _ = (float(x) for x in el)
        sat = satrec_from_row({
            "norad_id": 0, "epoch_utc": _NOMINAL_EPOCH_UTC, "bstar_per_earth_radii": bstar,
            "mean_motion_dot": 0.0, "mean_motion_ddot": 0.0, "eccentricity": e,
            "arg_perigee_deg": argp, "inclination_deg": i, "mean_anomaly_deg": m,
            "mean_motion_rev_per_day": n, "raan_deg": raan})
        if sat.method != "n":
            raise ValueError(f"deep-space element set (mean motion {n} rev/day): its SGP4 "
                             "states depend on the epoch, which is not an input")
        sat.jdsatepoch, sat.jdsatepochF = 0.0, 0.0  # tsince = (jd + fr) * 1440 minutes
        return sat

    def predict_rtn_km(self, features: pa.Table) -> np.ndarray:
        from sgp4.api import SatrecArray

        from orbit_correction.residuals import rtn_from_window

        dt = _col(features, "dt_s")
        el = np.stack([_col(features, c) for c in _SGP4_ELEMENT_INPUTS], axis=1)
        out = np.zeros((features.num_rows, 3), dtype=np.float64)
        if features.num_rows == 0:
            return out
        uniq, inv = np.unique(el, axis=0, return_inverse=True)
        inv = inv.ravel()
        order = np.lexsort((dt, inv))  # rows grouped by element set, then by dt
        g_sorted = inv[order]
        starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
        ends = np.r_[starts[1:], order.size]
        for c0 in range(0, uniq.shape[0], self.chunk_elsets):
            c1 = min(c0 + self.chunk_elsets, uniq.shape[0])
            rows = order[starts[c0]:ends[c1 - 1]]
            t_max = float(dt[rows].max())
            times = np.unique(np.concatenate(
                [[0.0], dt[rows], np.arange(0.0, t_max, self.aux_step_s)]))
            sats = [self._satrec(uniq[k], uniq[k, 6]) for k in range(c0, c1)]
            sats += [self._satrec(uniq[k], 0.0) for k in range(c0, c1)]
            days = np.floor(times / 86400.0)
            err, r, v = SatrecArray(sats).sgp4(days, times / 86400.0 - days)
            k_n = c1 - c0
            for j, k in enumerate(range(c0, c1)):
                g_rows = order[starts[k]:ends[k]]
                if uniq[k, 6] == 0.0:  # B* already 0: the same satellite, residual exactly 0
                    continue
                use = times <= dt[g_rows].max()
                if np.any(err[j, use]) or np.any(err[k_n + j, use]):
                    raise ValueError("SGP4 returned an error code for an element set in "
                                     "this table (with or without B*)")
                rtn = rtn_from_window(r[j, use], v[j, use], r[k_n + j, use])
                out[g_rows] = rtn[np.searchsorted(times[use], dt[g_rows])]
        return out


# --------------------------------------------------------------------------------------
# The plain network
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """Training settings for the plain MLP (exploratory values, logged with every run).

    With ``val_fraction > 0`` (the default) a run holds out that share of its own train
    objects (seeded, by object: :func:`~orbit_correction.dataset.object_holdout`) as an
    internal validation set, fits the scalings and the network on the rest, evaluates
    the validation loss every ``eval_every`` steps, cuts the learning rate by
    ``lr_factor`` after ``lr_patience`` evaluations without improvement (down to
    ``lr_final``), stops after ``patience`` evaluations without improvement or at the
    ``steps`` cap, and keeps the best checkpoint. An improvement is a validation loss
    below the best so far by more than ``min_rel_improvement`` of it. ``dev`` and
    ``dev_time`` play no part in stopping or in the checkpoint choice.

    With ``val_fraction = 0``: a fixed ``steps`` budget, cosine decay from ``lr`` to
    ``lr_final``, the last step kept.

    The step cap is 200,000 (2026-12-01; 100,000 before): on ``first_batch_v5`` the
    ``asinh`` and ``band_horizon`` runs stopped at 80,000-100,000 steps and two of 24 runs
    reached the old cap still improving, so the cap, not the stopping rule, ended them.
    Runs recorded before the change keep the cap in their record.
    """

    hidden: int = 256
    layers: int = 4
    lr: float = 1e-3
    lr_final: float = 1e-5
    steps: int = 200000
    batch: int = 16384
    weight_decay: float = 0.0
    log_every: int = 1000
    val_fraction: float = 0.10
    eval_every: int = 2000
    patience: int = 6
    lr_patience: int = 2
    lr_factor: float = 0.3
    min_rel_improvement: float = 1e-3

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

    ``clip``: a :class:`~orbit_correction.dataset.TargetClip` fitted on the same train
    windows, stored with the model and applied to every prediction in km while
    ``clip_enabled`` is true (the default; :func:`fit_mlp` always fits one). Set
    ``clip_enabled = False`` to see the network's own output, for evaluation.
    """

    feature_columns: tuple[str, ...] = T.HEADLINE_MODEL_INPUTS

    def __init__(self, net, encoder: D.FeatureEncoder, scaler: D.TargetScaler,
                 band_edges_km, device: str = "cpu", batch: int = 1 << 16,
                 clip: D.TargetClip | None = None, clip_enabled: bool = True) -> None:
        self.net, self.encoder, self.scaler = net, encoder, scaler
        self.band_edges_km = tuple(band_edges_km)
        self.device, self.batch = device, batch
        self.clip, self.clip_enabled = clip, clip_enabled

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
        km = self.scaler.inverse(out, cols["dt_s"], band)
        if self.clip is not None and self.clip_enabled:
            km = self.clip.apply(km, cols["dt_s"], band)
        return km


def _device_rows(data: D.ResidualData, encoder: D.FeatureEncoder, scaler: D.TargetScaler,
                 band_edges_km, device: str):
    """Encoded inputs, scaled targets and row weights of every row, as device tensors."""
    import torch

    cols = D.rows_of(data)
    band = D.altitude_band_index(cols["mean_motion_rev_per_day"], cols["eccentricity"],
                                 band_edges_km)
    x = torch.as_tensor(encoder.transform(cols), dtype=torch.float32, device=device)
    z = torch.as_tensor(scaler.transform(data.targets.reshape(-1, 3), cols["dt_s"], band),
                        dtype=torch.float32, device=device)
    w = torch.as_tensor(np.repeat(data.weight, data.n_horizons), dtype=torch.float32,
                        device=device)
    return x, z, w


def train_network(net, train: D.ResidualData, encoder: D.FeatureEncoder,
                  scaler: D.TargetScaler, cfg: TrainConfig, *, seed: int,
                  device: str = "cuda", band_edges_km=None, val: D.ResidualData | None = None,
                  ) -> tuple[NetworkCorrection, dict]:
    """Fit ``net`` on train windows with MSE in the scaler's space; return the model and log.

    The encoder and scaler must already be fitted on ``train`` (the fitting part, not
    ``val``). Rows are drawn uniformly with replacement, the loss weighted by window
    weight, Adam. With ``val`` (train-split windows of other objects): early stopping
    and best checkpoint as in :class:`TrainConfig`; without it, a cosine schedule over
    ``cfg.steps`` and the last step. All rows live on the device.

    Returns:
        ``(model, log)``: log holds the training loss every ``log_every`` steps, the
        validation evaluations, the stopping step, the best step and validation loss,
        whether the cap was hit, the wall time and the device.
    """
    import torch

    if np.any(train.split != "train") or (val is not None and np.any(val.split != "train")):
        raise ValueError("train (and validate) on train windows only")
    if val is not None and np.intersect1d(train.norad_id, val.norad_id).size:
        raise ValueError("validation objects must not be training objects")
    band_edges_km = tuple(band_edges_km or D.default_band_edges())
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    x, z, w = _device_rows(train, encoder, scaler, band_edges_km, device)
    xv = zv = wv = None
    if val is not None:
        xv, zv, wv = _device_rows(val, encoder, scaler, band_edges_km, device)
    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if val is None:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps,
                                                           eta_min=cfg.lr_final)
    else:
        # PyTorch cuts after more than `patience` bad evaluations: lr_patience - 1
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=cfg.lr_factor, patience=cfg.lr_patience - 1,
            threshold=cfg.min_rel_improvement, threshold_mode="rel", min_lr=cfg.lr_final)

    def val_loss() -> float:
        net.eval()
        tot = torch.zeros((), device=device, dtype=torch.float64)
        with torch.no_grad():
            for i in range(0, xv.shape[0], 1 << 16):
                d = net(xv[i:i + (1 << 16)]) - zv[i:i + (1 << 16)]
                tot += torch.sum(wv[i:i + (1 << 16)] * torch.sum(d**2, dim=1)).double()
        net.train()
        return float(tot / torch.sum(wv).double())

    n = x.shape[0]
    hist: list[dict[str, float]] = []
    evals: list[dict[str, float]] = []
    best = {"loss": float("inf"), "step": 0, "state": None}
    since_best = 0
    running = torch.zeros((), device=device)
    t0 = time.perf_counter()
    net.train()
    step = 0
    for step in range(1, cfg.steps + 1):
        idx = torch.randint(0, n, (cfg.batch,), device=device, generator=gen)
        pred = net(x[idx])
        wb = w[idx]
        loss = torch.sum(wb * torch.sum((pred - z[idx]) ** 2, dim=1)) / torch.sum(wb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if val is None:
            sched.step()
        running += loss.detach()
        if step % cfg.log_every == 0 or step == cfg.steps:
            k = cfg.log_every if step % cfg.log_every == 0 else step % cfg.log_every
            hist.append({"step": step, "loss": float(running) / k,
                         "lr": opt.param_groups[0]["lr"]})
            running.zero_()
        if val is not None and (step % cfg.eval_every == 0 or step == cfg.steps):
            vl = val_loss()
            if not np.isfinite(vl):
                raise FloatingPointError(f"validation loss {vl} at step {step}")
            evals.append({"step": step, "val_loss": vl, "lr": opt.param_groups[0]["lr"]})
            if vl < best["loss"] * (1 - cfg.min_rel_improvement):
                best = {"loss": vl, "step": step,
                        "state": {k: v.detach().clone() for k, v in net.state_dict().items()}}
                since_best = 0
            else:
                since_best += 1
            sched.step(vl)
            if since_best >= cfg.patience:
                break
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    if not hist or not np.isfinite(hist[-1]["loss"]):
        raise FloatingPointError("training diverged")
    if best["state"] is not None:
        net.load_state_dict(best["state"])
    model = NetworkCorrection(net, encoder, scaler, band_edges_km, device=device)
    return model, {
        "history": hist, "validation": evals, "stop_step": step,
        "hit_step_cap": bool(step == cfg.steps and since_best < cfg.patience),
        "best_step": best["step"] if val is not None else step,
        "best_val_loss": best["loss"] if val is not None else None,
        "train_wall_s": wall, "device": device, "train_rows": int(n),
        "fit_windows": train.n_windows, "val_windows": 0 if val is None else val.n_windows,
        "fit_objects": int(np.unique(train.norad_id).size),
        "val_objects": 0 if val is None else int(np.unique(val.norad_id).size),
        "n_parameters": int(sum(p.numel() for p in net.parameters())),
    }


def fit_mlp(train: D.ResidualData, scaling: str = D.DEFAULT_SCALING,
            cfg: TrainConfig | None = None, *, seed: int, device: str = "cuda", net=None,
            clip: str = D.DEFAULT_CLIP) -> tuple[NetworkCorrection, dict]:
    """Fit encoder, target scaler and prediction clip, then train a network, on ``train``.

    With ``cfg.val_fraction > 0`` the run's train windows are split by object first
    (:func:`~orbit_correction.dataset.object_holdout` with the run's seed): the
    scalings, the clip and the network are fitted on the fitting part, and the
    held-out objects drive early stopping. ``scaling`` defaults to
    :data:`~orbit_correction.dataset.DEFAULT_SCALING` (``asinh``) and ``clip`` (its
    granularity, :data:`~orbit_correction.dataset.CLIP_GRANULARITIES`) to
    :data:`~orbit_correction.dataset.DEFAULT_CLIP`; the clip is on in the returned
    model. ``cfg`` defaults to :class:`TrainConfig`. ``net`` defaults to
    :func:`build_plain_mlp` with ``cfg``'s width and depth; pass another module (17
    inputs, 3 outputs) to train it with the same recipe. Returns the model and a log
    with the training record and the fitted scalings' and clip's state.
    """
    import torch

    cfg = cfg or TrainConfig()
    edges = D.default_band_edges()
    val = None
    fit = train
    if cfg.val_fraction > 0:
        is_val = D.object_holdout(train.norad_id, cfg.val_fraction, seed)
        fit, val = train.select(~is_val), train.select(is_val)
        if val.n_windows == 0 or fit.n_windows == 0:
            raise ValueError("the validation hold-out left no windows on one side")
    torch.manual_seed(seed)  # the network's initial weights depend on the seed
    encoder = D.FeatureEncoder().fit(fit)
    band_w = D.altitude_band_index(fit.static_column("mean_motion_rev_per_day"),
                                   fit.static_column("eccentricity"), edges)
    scaler = D.make_scaler(scaling).fit(fit, band_w)
    if net is None:
        net = build_plain_mlp(encoder.n_encoded, hidden=cfg.hidden, layers=cfg.layers)
    model, log = train_network(net, fit, encoder, scaler, cfg, seed=seed, device=device,
                               band_edges_km=edges, val=val)
    model.clip = D.TargetClip(clip).fit(fit, band_w)
    log.update({"scaling": scaling, "train_windows": train.n_windows,
                "encoder": encoder.state(), "scaler": scaler.state(),
                "clip": model.clip.state()})
    return model, log


def target_range(train: D.ResidualData) -> tuple[np.ndarray, np.ndarray]:
    """Per-component minimum and maximum of the train targets (km), for :func:`clamp_rtn`.

    The same range as a ``global`` :class:`~orbit_correction.dataset.TargetClip`.
    """
    if np.any(train.split != "train"):
        raise ValueError("the clamp range comes from train windows only")
    y = train.targets.reshape(-1, 3)
    return y.min(axis=0), y.max(axis=0)


def clamp_rtn(pred_km: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Predictions clipped per component to ``[lo, hi]`` (the train targets' range).

    The ``global`` clip as a plain function, for arrays already in km. A guard against
    a network extrapolating far past anything it was trained on: under the ``asinh``
    scaling the inverse is ``sinh``, so a modest overshoot in scaled space becomes an
    exponentially large residual in km. Clipping in km to the train range is the same
    as clipping the scaled output to its train range only for scalings that are one
    monotone map per component over all rows (``raw_km``, ``asinh``). It is not the
    same for ``band_horizon`` or ``horizon_norm``, whose scaled ranges differ per
    (band, horizon) cell or per horizon. A trained network applies the clip itself
    (:class:`NetworkCorrection`, :class:`~orbit_correction.dataset.TargetClip`).
    """
    return np.clip(pred_km, lo, hi)
