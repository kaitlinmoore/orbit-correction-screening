"""Training and evaluation data: residual runs read under guards, plus input and target scaling.

This module is the only way model code reads residual rows. It exists so that a model
can't be trained or scored on data it must not see, by accident or by a stale file:

* **Run guards** (:func:`check_run`). A residual run is read only when its plan pins the
  repo's current ``config/splits.toml`` and ``config/residuals.toml`` (by SHA-256), its
  run directory is not under ``_superseded/``, it is the baseline truth (not a labeled
  sensitivity run such as ``dailyap``), every chunk has its completion marker for the
  same plan, and every chunk file still hashes to what its marker recorded. The pilots'
  rows carry split labels from before the time blocks and were moved to
  ``_superseded/``; their plans also pin an older ``splits.toml``, so either guard keeps
  them out.
* **Label guards** (:func:`load_residual_run`). Only ``train``, ``dev`` and ``dev_time``
  rows are served. The ``split`` column of every chunk is read on its own first; any
  other label (``test``, ``reserved_*``, ``excluded``) refuses the whole run before a
  feature or target of any row is read. The windows are then relabeled with the current
  split code (``generation.check_window_labels``, with the run's own last observed
  space-weather day and history end) and any difference is refused, so a rule change in
  the code with no config change can't pass either.
* **Inputs.** Models see only :data:`~orbit_correction.types.HEADLINE_MODEL_INPUTS`,
  through :meth:`ResidualData.feature_table`, which builds a table of exactly the
  columns a model declares after :func:`~orbit_correction.types.check_headline_feature_columns`
  has accepted the declaration. Targets are R, T and N in km.

Layout in memory. Every window of a run is sampled on the same horizon grid, and the
element set and the four start-of-prediction space-weather values are constant over a
window, so a run is held as per-window arrays (identity, labels, the 12 inputs other
than ``dt_s``) plus one grid ``dt_s`` (H,) and targets (W, H, 3). The loader checks both
facts and refuses a run where either fails.

Scaling. :class:`FeatureEncoder`, the target scalers (:data:`TARGET_SCALINGS`, default
:data:`DEFAULT_SCALING`) and the prediction clip (:class:`TargetClip`) are fitted on
``train`` windows only (their ``fit`` takes a :class:`ResidualData` and refuses one
holding other labels). The altitude band a scaler uses is recomputed from the inputs
(mean motion and eccentricity, :func:`altitude_band_index`), never read from the label
column, so a scaler works on rows that carry no labels, as in screening.

No statistic of a test-role or held-out row is computed here: such a row refuses its run
before anything but its label is read.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from orbit_correction import types as T

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "config"

#: Labels the loader serves. Everything else refuses the run (module docstring).
LOADABLE_SPLITS = ("train", "dev", "dev_time")

#: Configs a run's plan must pin at the repo's current bytes.
PINNED_CONFIGS = ("splits.toml", "residuals.toml")

#: The only truth label served: the headline truth (3-hour ap history). Labeled
#: sensitivity runs (``dailyap``) are comparisons, not training or evaluation data.
SERVED_RUN_LABELS = ("baseline",)

#: The flag generation sets on a window whose fitted truth start misfits SGP4 by more
#: than ``fit_rms_flag_m`` (RMS, 1 km in ``first_batch_v5``). Kept, not dropped, at
#: generation; how training treats it is :data:`MISFIT_MODES`.
MISFIT_FLAG = "fit_rms_above_threshold"

#: How training treats flagged windows: ``keep`` (weight 1, the default), ``downweight``
#: (weight ``misfit_weight``) or ``exclude`` (dropped from the data).
MISFIT_MODES = ("keep", "downweight", "exclude")

#: Inputs other than ``dt_s``: constant over a window.
STATIC_INPUTS = tuple(c for c in T.HEADLINE_MODEL_INPUTS if c != "dt_s")

#: WGS-72 constants used for the perigee altitude behind the altitude band, as in
#: ``catalog.py`` (where the label's ``perigee_alt_km`` comes from).
_MU_WGS72_KM3_S2 = 398600.8
_RE_WGS72_KM = 6378.135
_DAY_S = 86400.0


class RunRefused(ValueError):
    """A residual run (or part of one) the loader will not serve, with the reason."""


# --------------------------------------------------------------------------------------
# Run guards
# --------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json_sha256(obj: Any) -> str:
    """The run plan's hash, computed exactly as ``generation.run_generation`` does."""
    import hashlib

    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


@dataclass(frozen=True)
class RunInfo:
    """What a checked run is, for the experiment record.

    Attributes:
        run_dir: the run directory (resolved).
        run_id, label: from the plan.
        plan_sha256: hash of ``run_plan.json``'s content, as its chunk markers record.
        configs_sha256: the plan's config hashes (the pinned ones equal the repo's).
        code_commit: the commit the run was generated with.
        n_chunks: chunks, each verified.
        chunk_files: the chunk Parquet files, in chunk order.
        log_files: the chunk logs, in chunk order.
        last_observed_date_utc, history_end_utc: from the run manifest's label check,
            used to relabel windows at load.
    """

    run_dir: Path
    run_id: str
    label: str
    plan_sha256: str
    configs_sha256: dict[str, str]
    code_commit: str | None
    n_chunks: int
    chunk_files: tuple[Path, ...]
    log_files: tuple[Path, ...]
    last_observed_date_utc: str
    history_end_utc: str | None

    def record(self) -> dict[str, Any]:
        """JSON-ready provenance for an experiment record."""
        return {
            "run_dir": str(self.run_dir),
            "run_id": self.run_id,
            "label": self.label,
            "plan_sha256": self.plan_sha256,
            "configs_sha256": dict(self.configs_sha256),
            "generation_code_commit": self.code_commit,
            "n_chunks": self.n_chunks,
        }


def check_run(run_dir: str | Path, *, config_dir: str | Path = CONFIG_DIR,
              verify_hashes: bool = True) -> RunInfo:
    """Check that a residual run may be served; refuse it otherwise.

    Args:
        run_dir: the run directory (``run_plan.json``, ``run_manifest.json``, chunks).
        config_dir: the repo's ``config/`` (tests point it elsewhere).
        verify_hashes: re-hash every chunk Parquet and log file against its marker
            (on by default; it reads every byte once).

    Raises:
        RunRefused: under ``_superseded/``; plan or manifest missing or disagreeing;
            a pinned config's hash differs from the repo's current file; a label other
            than :data:`SERVED_RUN_LABELS`; a missing, foreign or damaged chunk; no
            label-check record.
    """
    run_dir = Path(run_dir).resolve()
    if "_superseded" in run_dir.parts:
        raise RunRefused(f"{run_dir} is under _superseded/: set aside, never served")
    plan_path, man_path = run_dir / "run_plan.json", run_dir / "run_manifest.json"
    if not plan_path.is_file() or not man_path.is_file():
        raise RunRefused(f"{run_dir}: run_plan.json and run_manifest.json are both required")
    plan = json.loads(plan_path.read_text())
    man = json.loads(man_path.read_text())
    plan_sha = _json_sha256(plan)
    if man.get("plan_sha256") != plan_sha:
        raise RunRefused(f"{run_dir}: run_manifest.json records another plan than run_plan.json")

    pinned = plan.get("configs_sha256") or {}
    config_dir = Path(config_dir)
    for name in PINNED_CONFIGS:
        want = pinned.get(name)
        have = _sha256_file(config_dir / name)
        if want is None:
            raise RunRefused(f"{run_dir}: its plan does not pin {name}")
        if want != have:
            raise RunRefused(
                f"{run_dir}: its plan pins {name} {want[:12]}..., the repo's is {have[:12]}...: "
                "rows were generated under other split or residual settings")
    label = plan.get("label")
    if label not in SERVED_RUN_LABELS:
        raise RunRefused(f"{run_dir}: run label {label!r} is a labeled comparison, not served "
                         f"(served: {SERVED_RUN_LABELS})")

    n_chunks = man.get("n_chunks")
    if not isinstance(n_chunks, int) or n_chunks <= 0:
        raise RunRefused(f"{run_dir}: manifest has no chunk count")
    chunks, logs = [], []
    for k in range(n_chunks):
        base = run_dir / f"chunk_{k:05d}"
        marker = Path(f"{base}.done.json")
        pq_path, log_path = Path(f"{base}.parquet"), Path(f"{base}.log.jsonl")
        if not marker.is_file() or not pq_path.is_file() or not log_path.is_file():
            raise RunRefused(f"{run_dir}: chunk {k} is incomplete (marker, rows or log missing)")
        m = json.loads(marker.read_text())
        if m.get("plan_sha256") != plan_sha or m.get("run_id") != plan.get("run_id"):
            raise RunRefused(f"{run_dir}: chunk {k}'s marker belongs to another plan")
        if verify_hashes:
            if _sha256_file(pq_path) != m.get("parquet_sha256"):
                raise RunRefused(f"{run_dir}: chunk {k}'s rows don't hash to its marker")
            if _sha256_file(log_path) != m.get("log_sha256"):
                raise RunRefused(f"{run_dir}: chunk {k}'s log doesn't hash to its marker")
        chunks.append(pq_path)
        logs.append(log_path)

    lc = man.get("label_check") or {}
    if "last_observed_date_utc" not in lc:
        raise RunRefused(f"{run_dir}: manifest has no label check (last observed day unknown)")
    return RunInfo(
        run_dir=run_dir, run_id=str(plan.get("run_id")), label=str(label),
        plan_sha256=plan_sha, configs_sha256=dict(pinned),
        code_commit=(plan.get("code") or {}).get("commit"), n_chunks=n_chunks,
        chunk_files=tuple(chunks), log_files=tuple(logs),
        last_observed_date_utc=str(lc["last_observed_date_utc"]),
        history_end_utc=lc.get("history_end_utc"),
    )


# --------------------------------------------------------------------------------------
# The data
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualData:
    """Residual windows of one run, train/dev/dev_time only, on a common horizon grid.

    Per-window arrays are shape (W,); ``static`` is (W, 12) in :data:`STATIC_INPUTS`
    order; ``dt_s`` is (H,); ``targets`` is (W, H, 3): R, T, N in km (cheap minus truth).

    Attributes:
        info: the run's provenance (:class:`RunInfo`).
        window_index: the generation log's window index (stable identity in the run).
        norad_id, start_epoch_tt_s: window identity. The start epoch is kept for
            grouping (time blocks) and identity only: it is not a model input.
        split: ``train``, ``dev`` or ``dev_time``.
        altitude_band, solar_activity_bin, eccentricity_bin: reporting strata. Band and
            solar bin are the rows' labels; the eccentricity bin is the generation
            log's (``config/generation.toml`` edges).
        time_block: the ``dev_time`` block's phase name, ``""`` for other windows.
        misfit_flag: the window carries :data:`MISFIT_FLAG`.
        weight: training weight per window (from the misfit mode).
        static, dt_s, targets: see above.
        misfit_mode: how flagged windows were treated.
    """

    info: RunInfo
    window_index: np.ndarray
    norad_id: np.ndarray
    start_epoch_tt_s: np.ndarray
    split: np.ndarray
    altitude_band: np.ndarray
    solar_activity_bin: np.ndarray
    eccentricity_bin: np.ndarray
    time_block: np.ndarray
    misfit_flag: np.ndarray
    weight: np.ndarray
    static: np.ndarray
    dt_s: np.ndarray
    targets: np.ndarray
    misfit_mode: str = "keep"
    _per_window: tuple[str, ...] = field(default=(
        "window_index", "norad_id", "start_epoch_tt_s", "split", "altitude_band",
        "solar_activity_bin", "eccentricity_bin", "time_block", "misfit_flag", "weight",
        "static", "targets"), repr=False)

    @property
    def n_windows(self) -> int:
        return int(self.norad_id.shape[0])

    @property
    def n_horizons(self) -> int:
        return int(self.dt_s.shape[0])

    def select(self, mask_or_index: np.ndarray) -> ResidualData:
        """A subset of windows (boolean mask or integer index, in that order)."""
        sel = np.asarray(mask_or_index)
        return replace(self, **{k: getattr(self, k)[sel] for k in self._per_window})

    def only(self, *splits: str) -> ResidualData:
        """The windows with one of these split labels."""
        bad = set(splits) - set(LOADABLE_SPLITS)
        if bad:
            raise RunRefused(f"not served: {sorted(bad)}")
        return self.select(np.isin(self.split, list(splits)))

    def static_column(self, name: str) -> np.ndarray:
        """One input other than ``dt_s``, per window (W,)."""
        return self.static[:, STATIC_INPUTS.index(name)]

    def feature_table(self, model: T.CorrectionModel) -> pa.Table:
        """Rows (window-major, then horizon) holding exactly ``model.feature_columns``.

        The model's declaration is checked with ``check_headline_feature_columns``
        first, and the table carries nothing else (no identity, label, time or
        target column), so a model can read only what it declared.
        """
        T.check_headline_feature_columns(model)
        w, h = self.n_windows, self.n_horizons
        cols = {}
        for name in model.feature_columns:
            if name == "dt_s":
                cols[name] = pa.array(np.tile(self.dt_s, w), type=pa.float64())
            else:
                cols[name] = pa.array(np.repeat(self.static_column(name), h), type=pa.float64())
        if not cols:  # a model that reads nothing still gets the right row count
            return pa.table({"_rows": pa.nulls(w * h)}).drop_columns(["_rows"])
        return pa.table(cols)

    def predict(self, model: T.CorrectionModel) -> np.ndarray:
        """Run ``model`` on these windows through the contract; (W, H, 3) km."""
        table = self.feature_table(model)
        out = T.check_correction_output(table, model.predict_rtn_km(table))
        return np.asarray(out, dtype=np.float64).reshape(self.n_windows, self.n_horizons, 3)


def _read_split_labels(files: Sequence[Path]) -> None:
    """Refuse the run if any chunk holds a label the loader doesn't serve.

    Reads the ``split`` column alone, so nothing else of an unserved row is read.
    """
    for f in files:
        labels = pc.unique(pq.read_table(f, columns=["split"]).column("split")).to_pylist()
        bad = sorted(set(labels) - set(LOADABLE_SPLITS))
        if bad:
            raise RunRefused(
                f"{f.name} holds rows labeled {bad}: only {LOADABLE_SPLITS} are served, so the "
                "whole run is refused before any of its features or targets are read")


def _read_logs(files: Sequence[Path]) -> dict[tuple[int, float], dict[str, Any]]:
    """Kept-window log records keyed by (NORAD ID, epoch TT seconds)."""
    out: dict[tuple[int, float], dict[str, Any]] = {}
    for f in files:
        with open(f) as fh:
            for line in fh:
                rec = json.loads(line)
                if rec.get("status") != "ok":
                    continue
                key = (int(rec["norad_id"]), float(rec["epoch_tt_s"]))
                if key in out:
                    raise RunRefused(f"window {key} appears twice in the run's logs")
                out[key] = rec
    return out


def load_residual_run(run_dir: str | Path, *, misfit: str = "keep", misfit_weight: float = 0.1,
                      config_dir: str | Path = CONFIG_DIR, verify_hashes: bool = True,
                      ) -> ResidualData:
    """Read a residual run under every guard in the module docstring.

    Args:
        run_dir: the run directory.
        misfit: :data:`MISFIT_MODES`; default ``keep``.
        misfit_weight: window weight under ``downweight`` (exploratory value).
        config_dir: the repo's ``config/``.
        verify_hashes: see :func:`check_run`.

    Raises:
        RunRefused: from :func:`check_run`; an unserved label; a window whose labels
            the current split code doesn't reproduce; a window whose inputs change
            within it, whose horizons differ from the run's grid, with a null headline
            input, or with no log record.
    """
    from orbit_correction import generation, splits

    if misfit not in MISFIT_MODES:
        raise ValueError(f"misfit must be one of {MISFIT_MODES}, got {misfit!r}")
    if not 0.0 < misfit_weight <= 1.0:
        raise ValueError("misfit_weight must be in (0, 1]")
    info = check_run(run_dir, config_dir=config_dir, verify_hashes=verify_hashes)
    _read_split_labels(info.chunk_files)

    tables = []
    for f in info.chunk_files:
        t = pq.read_table(f)
        T.validate_residual_table(t)
        tables.append(t)
    table = pa.concat_tables(tables)
    for name in T.HEADLINE_MODEL_INPUTS:
        if table.column(name).null_count:
            raise RunRefused(f"headline input {name!r} has {table.column(name).null_count} nulls; "
                             "the loader does not fill missing values")

    nid = table.column("norad_id").to_numpy()
    start = table.column("start_epoch_tt_s").to_numpy()
    dt = table.column("dt_s").to_numpy()
    # windows in order of appearance; rows sorted by window then dt
    order = np.lexsort((dt, start, nid))
    nid, start, dt = nid[order], start[order], dt[order]
    new = np.ones(nid.shape, dtype=bool)
    new[1:] = (nid[1:] != nid[:-1]) | (start[1:] != start[:-1])
    first = np.flatnonzero(new)
    n_w = first.size
    sizes = np.diff(np.append(first, nid.size))
    if np.any(sizes != sizes[0]):
        raise RunRefused("windows have different numbers of horizons")
    n_h = int(sizes[0])
    grid = dt[:n_h].copy()
    if not np.array_equal(dt.reshape(n_w, n_h), np.broadcast_to(grid, (n_w, n_h))):
        raise RunRefused("windows are sampled on different horizon grids")

    def per_row(name: str) -> np.ndarray:
        return table.column(name).to_numpy(zero_copy_only=False)[order].reshape(n_w, n_h)

    static = np.empty((n_w, len(STATIC_INPUTS)), dtype=np.float64)
    for j, name in enumerate(STATIC_INPUTS):
        v = per_row(name).astype(np.float64)
        if np.any(v != v[:, :1]):
            raise RunRefused(f"input {name!r} changes within a window")
        static[:, j] = v[:, 0]
    labels = {}
    for name in ("split", "altitude_band", "solar_activity_bin"):
        v = per_row(name)
        if np.any(v != v[:, :1]):
            raise RunRefused(f"label {name!r} changes within a window")
        labels[name] = v[:, 0].astype(str)
    targets = np.stack([per_row(c).astype(np.float64) for c in T.TARGET_COLUMNS], axis=-1)
    w_nid, w_start = nid[first], start[first]

    # relabel with the current split code; refuse any difference
    split_cfg = splits.load_split_config(Path(config_dir) / "splits.toml")
    windows_tbl = pa.table({"norad_id": pa.array(w_nid, type=pa.int64()),
                            "epoch_tt_s": pa.array(w_start, type=pa.float64()),
                            "split": pa.array(labels["split"].tolist(), type=pa.string())})
    try:
        generation.check_window_labels(windows_tbl, split_cfg, info.last_observed_date_utc,
                                       info.history_end_utc)
    except ValueError as exc:
        raise RunRefused(str(exc)) from exc

    logs = _read_logs(info.log_files)
    recs = []
    for k in zip(w_nid.tolist(), w_start.tolist(), strict=True):
        rec = logs.get((int(k[0]), float(k[1])))
        if rec is None:
            raise RunRefused(f"window {k} has rows but no kept-window log record")
        recs.append(rec)
    window_index = np.array([r["window_index"] for r in recs], dtype=np.int64)
    ecc_bin = np.array([r.get("eccentricity_bin", "") for r in recs], dtype=str)
    flag = np.array([MISFIT_FLAG in (r.get("flags") or []) for r in recs], dtype=bool)

    time_block = np.full(n_w, "", dtype=object)
    end = w_start + split_cfg.max_horizon_days * _DAY_S
    for b in split_cfg.time_blocks:
        inside = (w_start >= b.start_tt_s) & (end <= b.end_tt_s) & (labels["split"] == "dev_time")
        time_block[inside] = b.phase
    if np.any((labels["split"] == "dev_time") & (time_block == "")):
        raise RunRefused("a dev_time window lies in no time block")

    weight = np.ones(n_w, dtype=np.float64)
    if misfit == "downweight":
        weight[flag] = misfit_weight
    by_index = np.argsort(window_index, kind="stable")
    data = ResidualData(
        info=info, window_index=window_index, norad_id=w_nid.astype(np.int64),
        start_epoch_tt_s=w_start, split=labels["split"], altitude_band=labels["altitude_band"],
        solar_activity_bin=labels["solar_activity_bin"], eccentricity_bin=ecc_bin,
        time_block=time_block.astype(str), misfit_flag=flag, weight=weight, static=static,
        dt_s=grid, targets=targets, misfit_mode=misfit,
    ).select(by_index)
    if misfit == "exclude":
        data = data.select(~data.misfit_flag)
    return data


# --------------------------------------------------------------------------------------
# Strata recomputed from the inputs
# --------------------------------------------------------------------------------------


def perigee_altitude_km(mean_motion_rev_per_day: np.ndarray,
                        eccentricity: np.ndarray) -> np.ndarray:
    """Perigee altitude from the element set, as ``catalog.py`` computes it (WGS-72)."""
    n_rad_s = np.asarray(mean_motion_rev_per_day, dtype=np.float64) * 2 * np.pi / 86400.0
    a = np.cbrt(_MU_WGS72_KM3_S2 / n_rad_s**2)
    return a * (1 - np.asarray(eccentricity, dtype=np.float64)) - _RE_WGS72_KM


def band_labels(edges: Sequence[float]) -> tuple[str, ...]:
    """Labels of the bins ``[-inf, e0), ..., [e_last, inf)``, as ``residuals.bin_label``."""
    fmt = [f"{e:g}" for e in edges]
    return (f"<{fmt[0]}", *(f"{a}-{b}" for a, b in zip(fmt[:-1], fmt[1:], strict=True)),
            f">={fmt[-1]}")


def bin_index(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Bin of each value, half-open ``[e_i, e_i+1)``, 0 for below the first edge."""
    v = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        raise ValueError("cannot bin a non-finite value")
    return np.searchsorted(np.asarray(edges, dtype=np.float64), v, side="right")


def altitude_band_index(mean_motion_rev_per_day: np.ndarray, eccentricity: np.ndarray,
                        edges_km: Sequence[float]) -> np.ndarray:
    """Altitude band of each element set from its inputs, index into :func:`band_labels`."""
    return bin_index(perigee_altitude_km(mean_motion_rev_per_day, eccentricity), edges_km)


def default_band_edges() -> tuple[float, ...]:
    from orbit_correction.residuals import load_residual_config

    return load_residual_config(CONFIG_DIR / "residuals.toml").altitude_edges_km


# --------------------------------------------------------------------------------------
# Input encoding (fitted on train)
# --------------------------------------------------------------------------------------

_ANGLES = ("raan_deg", "arg_perigee_deg", "mean_anomaly_deg")


def _require_train(data: ResidualData) -> None:
    if data.n_windows == 0 or np.any(data.split != "train"):
        raise ValueError("scalings are fitted on train windows only; pass data.only('train')")


@dataclass
class FeatureEncoder:
    """The headline inputs as a network sees them: encoded, then standardised on train.

    Encoding (fixed, no fitted values): ``dt_s`` as ``dt / 7 d`` and ``log(dt / 60 s)``;
    each angle (RAAN, argument of perigee, mean anomaly) as its sine and cosine, so
    359 and 1 degree are neighbours; B* as ``log10`` (the catalog filter keeps it in
    (0, 0.01] /ER); the mean-motion derivative as ``asinh(x / s)`` with ``s`` the train
    median of ``|x|`` (it is signed and spans decades); the rest as they are. Then every
    encoded column is standardised with the train mean and standard deviation.
    17 encoded columns from the 13 inputs. The same 13 inputs, no others.
    """

    ndot_scale: float = 1.0
    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    input_columns: tuple[str, ...] = T.HEADLINE_MODEL_INPUTS

    @staticmethod
    def _encode_dt(dt_s: np.ndarray) -> np.ndarray:
        dt = np.asarray(dt_s, dtype=np.float64)
        return np.stack([dt / (7 * _DAY_S), np.log(dt / 60.0)], axis=-1)

    def _encode_static(self, cols: dict[str, np.ndarray]) -> np.ndarray:
        out = [np.asarray(cols[name], dtype=np.float64)
               for name in ("mean_motion_rev_per_day", "eccentricity", "inclination_deg")]
        for name in _ANGLES:
            a = np.deg2rad(np.asarray(cols[name], dtype=np.float64))
            out += [np.sin(a), np.cos(a)]
        out.append(np.log10(np.asarray(cols["bstar_per_earth_radii"], dtype=np.float64)))
        out.append(np.arcsinh(np.asarray(cols["mean_motion_dot"], dtype=np.float64)
                              / self.ndot_scale))
        out += [np.asarray(cols[name], dtype=np.float64) for name in T.SPACE_WEATHER_MODEL_INPUTS]
        return np.stack(out, axis=-1)

    @property
    def n_encoded(self) -> int:
        return 2 + 3 + 2 * len(_ANGLES) + 2 + len(T.SPACE_WEATHER_MODEL_INPUTS)

    def fit(self, train: ResidualData) -> FeatureEncoder:
        """Fit the scale of the mean-motion derivative and the standardisation on train.

        Every train window carries the whole horizon grid with one weight, so over rows
        the static columns' statistics are the weighted statistics over windows and the
        dt columns' are the grid's own: computed that way, without building the rows.
        """
        _require_train(train)
        med = float(np.median(np.abs(train.static_column("mean_motion_dot"))))
        self.ndot_scale = med if med > 0 else 1.0
        enc_s = self._encode_static({c: train.static_column(c) for c in STATIC_INPUTS})
        enc_t = self._encode_dt(train.dt_s)
        mean_s = np.average(enc_s, axis=0, weights=train.weight)
        var_s = np.average((enc_s - mean_s) ** 2, axis=0, weights=train.weight)
        mean = np.concatenate([enc_t.mean(axis=0), mean_s])
        std = np.sqrt(np.concatenate([enc_t.var(axis=0), var_s]))
        std[std == 0] = 1.0
        self.mean, self.std = mean, std
        return self

    def transform(self, cols: dict[str, np.ndarray]) -> np.ndarray:
        """Encoded, standardised rows (N, 17) from input columns (each (N,))."""
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureEncoder.fit first")
        enc = np.concatenate([self._encode_dt(cols["dt_s"]), self._encode_static(cols)], axis=-1)
        return (enc - self.mean) / self.std

    def state(self) -> dict[str, Any]:
        return {"ndot_scale": self.ndot_scale, "mean": self.mean.tolist(),
                "std": self.std.tolist()}


# --------------------------------------------------------------------------------------
# Target scaling (fitted on train)
# --------------------------------------------------------------------------------------


def _log_interp(dt_query: np.ndarray, grid: np.ndarray, table: np.ndarray) -> np.ndarray:
    """``table`` (..., H) at the grid, interpolated linearly in log dt; clamped at the ends."""
    x = np.log(np.asarray(dt_query, dtype=np.float64))
    xp = np.log(grid)
    flat = table.reshape(-1, grid.size)
    return np.stack([np.interp(x, xp, row) for row in flat]).reshape(*table.shape[:-1], x.size)


class TargetScaler:
    """Maps (R, T, N) km to the space the loss is computed in, and back.

    ``transform(y, dt_s, band)`` and ``inverse(z, dt_s, band)`` take rows: ``y`` and
    ``z`` (N, 3), ``dt_s`` (N,), ``band`` (N,) altitude-band indices from the inputs
    (:func:`altitude_band_index`). ``fit`` reads train windows only.
    """

    name = "base"

    def fit(self, train: ResidualData, band: np.ndarray) -> TargetScaler:
        raise NotImplementedError

    def transform(self, y: np.ndarray, dt_s: np.ndarray, band: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def inverse(self, z: np.ndarray, dt_s: np.ndarray, band: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def state(self) -> dict[str, Any]:
        return {}


class RawKm(TargetScaler):
    """Raw km, divided by one constant (the train RMS over all components and rows).

    One scalar, so the loss is the raw-km MSE times a constant: every km counts the
    same wherever it is, and the 250-400 km band's thousands of km dominate.
    """

    name = "raw_km"

    def fit(self, train, band):
        _require_train(train)
        w = train.weight[:, None, None]
        n = np.sum(w) * train.n_horizons * 3
        self.scale = float(np.sqrt(np.sum(w * train.targets**2) / n))
        return self

    def transform(self, y, dt_s, band):
        return y / self.scale

    def inverse(self, z, dt_s, band):
        return z * self.scale

    def state(self):
        return {"scale_km": self.scale}


class BandHorizonStandardiser(TargetScaler):
    """Per altitude band, horizon and component: subtract the train mean, divide by the std.

    The statistics are tables over the run's horizon grid; off-grid horizons are
    interpolated in log dt. Each (band, horizon) cell then weighs about the same in the
    loss, whatever its size in km. A band with no train window is refused at use.
    """

    name = "band_horizon"

    def fit(self, train, band):
        _require_train(train)
        self.grid = train.dt_s.copy()
        nb = int(band.max()) + 1 if band.size else 0
        self.n_bands = nb
        self.mean = np.zeros((nb, 3, train.n_horizons))
        self.std = np.ones((nb, 3, train.n_horizons))
        self.present = np.zeros(nb, dtype=bool)
        for b in range(nb):
            m = band == b
            if not m.any():
                continue
            self.present[b] = True
            y, w = train.targets[m], train.weight[m][:, None, None]
            mu = np.sum(w * y, axis=0) / np.sum(w)
            var = np.sum(w * (y - mu) ** 2, axis=0) / np.sum(w)
            sd = np.sqrt(var)
            sd[sd == 0] = 1.0
            self.mean[b], self.std[b] = mu.T, sd.T
        return self

    def _stats(self, dt_s, band):
        band = np.asarray(band)
        if np.any(band >= self.n_bands) or not np.all(self.present[band]):
            raise ValueError("an altitude band with no train windows has no scaling")
        mu = _log_interp(dt_s, self.grid, self.mean)  # (nb, 3, N)
        sd = _log_interp(dt_s, self.grid, self.std)
        idx = np.arange(band.size)
        return mu[band, :, idx], sd[band, :, idx]

    def transform(self, y, dt_s, band):
        mu, sd = self._stats(dt_s, band)
        return (y - mu) / sd

    def inverse(self, z, dt_s, band):
        mu, sd = self._stats(dt_s, band)
        return z * sd + mu

    def state(self):
        return {"grid_n": int(self.grid.size), "bands_present": self.present.tolist()}


class SignedLog(TargetScaler):
    """``asinh(y / s_c)``, then standardised; ``s_c`` is the train median of ``|y_c|``.

    Linear below ``s_c`` and logarithmic above, so the loss is about relative error
    for large residuals: a 10% miss at 5,000 km and at 50 km cost about the same.
    """

    name = "asinh"

    def fit(self, train, band):
        _require_train(train)
        y = train.targets.reshape(-1, 3)
        w = np.repeat(train.weight, train.n_horizons)
        self.s = np.array([_weighted_median(np.abs(y[:, c]), w) for c in range(3)])
        self.s[self.s == 0] = 1.0
        z = np.arcsinh(y / self.s)
        self.mu = np.average(z, axis=0, weights=w)
        self.sd = np.sqrt(np.average((z - self.mu) ** 2, axis=0, weights=w))
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, y, dt_s, band):
        return (np.arcsinh(y / self.s) - self.mu) / self.sd

    def inverse(self, z, dt_s, band):
        return np.sinh(z * self.sd + self.mu) * self.s

    def state(self):
        return {"s_km": self.s.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist()}


class HorizonNormalised(TargetScaler):
    """``y / s_c(dt)``: divided by the train RMS of the component at that horizon, all bands.

    Removes the growth with horizon but not the spread between bands, so the low band
    still dominates each horizon. No centring. Off-grid horizons interpolate in log dt.
    """

    name = "horizon_norm"

    def fit(self, train, band):
        _require_train(train)
        self.grid = train.dt_s.copy()
        w = train.weight[:, None, None]
        rms = np.sqrt(np.sum(w * train.targets**2, axis=0) / np.sum(w))  # (H, 3)
        rms[rms == 0] = 1.0
        self.rms = rms.T  # (3, H)
        return self

    def _s(self, dt_s):
        return _log_interp(dt_s, self.grid, self.rms).T  # (N, 3)

    def transform(self, y, dt_s, band):
        return y / self._s(dt_s)

    def inverse(self, z, dt_s, band):
        return z * self._s(dt_s)


#: The target scalings compared on the plain MLP; every one stays selectable.
TARGET_SCALINGS: dict[str, type[TargetScaler]] = {
    c.name: c for c in (RawKm, BandHorizonStandardiser, SignedLog, HorizonNormalised)
}

#: The default target scaling (2026-12-01): ``asinh``, with the loss the MSE in its
#: scaled space. On ``first_batch_v5`` it was best or within the intervals from 1 day
#: on in every altitude band and made the fewest windows worse than SGP4 (methodology,
#: "Model inputs, targets and evaluation"). To be rechecked on the regenerated batch.
DEFAULT_SCALING = "asinh"


# --------------------------------------------------------------------------------------
# Prediction clip: the train targets' range (fitted on train)
# --------------------------------------------------------------------------------------

#: Granularities of :class:`TargetClip`.
CLIP_GRANULARITIES = ("global", "band_horizon")

#: The clip a trained network applies by default (2026-12-01, pending the comparison of
#: the two granularities on rescored predictions).
DEFAULT_CLIP = "global"


class TargetClip:
    """Clips predicted (R, T, N) km to the range of the train targets.

    Why: a network can extrapolate past anything it was trained on, and under the
    ``asinh`` scaling the inverse is ``sinh``, so a modest overshoot in scaled space
    becomes an exponentially large residual in km (up to 8e8 km on one ``dev`` window
    of ``first_batch_v5``). A residual outside every train target's range is not a
    correction the data supports, so the prediction is clipped to that range, per
    component, in km.

    Granularities:

    * ``global``: one ``[min, max]`` per component over every train row.
    * ``band_horizon``: ``[min, max]`` per altitude band, horizon and component over the
      band's train windows at that horizon, tighter at short horizons and in quiet
      bands. Between grid horizons both bounds are interpolated linearly in log dt (as
      :class:`BandHorizonStandardiser` interpolates its statistics); below the first
      grid horizon and above the last, the end values are used, so any ``dt >= 0``
      works. A band with no train window gets the global range.

    In km, the clip is the same as clipping the scaled output only when the scaling is
    one monotone map per component (``raw_km``, ``asinh``); for ``band_horizon`` and
    ``horizon_norm`` the scaled range differs per cell or per horizon, so the two are
    not the same. The band is recomputed from the inputs (:func:`altitude_band_index`),
    as the scalers do. Fitted on train windows only (the fitting part of a run).
    """

    def __init__(self, granularity: str = DEFAULT_CLIP) -> None:
        if granularity not in CLIP_GRANULARITIES:
            raise ValueError(f"clip granularity must be one of {CLIP_GRANULARITIES}, "
                             f"got {granularity!r}")
        self.granularity = granularity

    def fit(self, train: ResidualData, band: np.ndarray) -> TargetClip:
        """Ranges from the train windows' targets; ``band`` is each window's band index."""
        _require_train(train)
        y = train.targets
        self.lo = y.reshape(-1, 3).min(axis=0)
        self.hi = y.reshape(-1, 3).max(axis=0)
        if self.granularity == "band_horizon":
            band = np.asarray(band)
            self.grid = train.dt_s.copy()
            nb = int(band.max()) + 1
            self.present = np.zeros(nb, dtype=bool)
            self.lo_cell = np.empty((nb, 3, train.n_horizons))
            self.hi_cell = np.empty((nb, 3, train.n_horizons))
            for b in range(nb):
                m = band == b
                self.present[b] = m.any()
                yb = y[m] if m.any() else y  # absent band: the global range, per horizon
                self.lo_cell[b] = yb.min(axis=0).T
                self.hi_cell[b] = yb.max(axis=0).T
                if not m.any():
                    self.lo_cell[b] = self.lo[:, None]
                    self.hi_cell[b] = self.hi[:, None]
        return self

    def bounds(self, dt_s: np.ndarray, band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds (N, 3) for rows with these ``dt_s`` and band indices."""
        n = np.asarray(dt_s).shape[0]
        if self.granularity == "global":
            return np.broadcast_to(self.lo, (n, 3)), np.broadcast_to(self.hi, (n, 3))
        band = np.asarray(band)
        udt, inv = np.unique(np.asarray(dt_s, dtype=np.float64), return_inverse=True)
        udt = np.clip(udt, self.grid[0], self.grid[-1])  # ends held (and no log of 0)
        lo_t = _log_interp(udt, self.grid, self.lo_cell)  # (nb, 3, U)
        hi_t = _log_interp(udt, self.grid, self.hi_cell)
        known = (band < self.present.size)
        known[known] = self.present[band[known]]
        b = np.where(known, band, 0)
        lo, hi = lo_t[b, :, inv.ravel()], hi_t[b, :, inv.ravel()]  # (N, 3)
        lo[~known], hi[~known] = self.lo, self.hi
        return lo, hi

    def apply(self, pred_km: np.ndarray, dt_s: np.ndarray, band: np.ndarray) -> np.ndarray:
        """``pred_km`` (N, 3) clipped to the bounds of its rows."""
        lo, hi = self.bounds(dt_s, band)
        return np.clip(pred_km, lo, hi)

    def apply_windows(self, data: ResidualData, pred_km: np.ndarray,
                      band_edges_km: Sequence[float] | None = None) -> np.ndarray:
        """Predictions (W, H, 3) on ``data``'s windows clipped, rows built from its inputs."""
        edges = tuple(band_edges_km or default_band_edges())
        band = altitude_band_index(data.static_column("mean_motion_rev_per_day"),
                                   data.static_column("eccentricity"), edges)
        rows = self.apply(np.asarray(pred_km, dtype=np.float64).reshape(-1, 3),
                          np.tile(data.dt_s, data.n_windows), np.repeat(band, data.n_horizons))
        return rows.reshape(data.n_windows, data.n_horizons, 3)

    def state(self) -> dict[str, Any]:
        out = {"granularity": self.granularity, "lo_km": self.lo.tolist(),
               "hi_km": self.hi.tolist()}
        if self.granularity == "band_horizon":
            out["bands_present"] = self.present.tolist()
        return out


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    o = np.argsort(values, kind="stable")
    cw = np.cumsum(weights[o])
    return float(values[o][np.searchsorted(cw, 0.5 * cw[-1])])


def make_scaler(name: str) -> TargetScaler:
    if name not in TARGET_SCALINGS:
        raise ValueError(f"unknown target scaling {name!r}; one of {sorted(TARGET_SCALINGS)}")
    return TARGET_SCALINGS[name]()


def rows_of(data: ResidualData) -> dict[str, np.ndarray]:
    """Every row of ``data`` (window-major) as a dict of input columns (each (W * H,))."""
    h = data.n_horizons
    cols = {c: np.repeat(data.static_column(c), h) for c in STATIC_INPUTS}
    cols["dt_s"] = np.tile(data.dt_s, data.n_windows)
    return cols


def object_holdout(norad_id: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Mask of windows whose object falls in a seeded ``fraction`` of objects.

    The draw is per object, ``sha256("<seed>:earlystop:<NORAD ID>")`` read as in
    ``splits.object_draw``, so an object is held out in every subset it appears in: the
    fitting parts of nested subsets stay nested. Used for early stopping inside a
    training run, on train-split windows only.
    """
    import hashlib

    ids = np.asarray(norad_id, dtype=np.int64)
    uniq, inv = np.unique(ids, return_inverse=True)
    draw = np.array([int.from_bytes(hashlib.sha256(f"{seed}:earlystop:{int(i)}".encode())
                                    .digest()[:8], "big") / 2.0**64 for i in uniq])
    return (draw < fraction)[inv]


def nested_window_subsets(train: ResidualData, sizes: Sequence[int], seed: int
                          ) -> dict[int, np.ndarray]:
    """Nested subsets of train windows: each size's windows contain every smaller size's.

    One seeded permutation of the windows (by window index, so it doesn't depend on
    the order they were read in), cut at each size. A size above the number of windows
    is refused.
    """
    _require_train(train)
    rng = np.random.default_rng(seed)
    perm = np.argsort(train.window_index, kind="stable")[rng.permutation(train.n_windows)]
    out = {}
    for n in sorted(sizes):
        if n > train.n_windows:
            raise ValueError(f"size {n} is above the {train.n_windows} train windows")
        out[int(n)] = np.sort(perm[:n])
    return out
