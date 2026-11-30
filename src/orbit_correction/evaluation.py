"""Development metrics of a correction: error in curvilinear R, T, N and their norm.

What is measured. For each window and horizon, the residual left after a correction:
``e = y - y_hat``, where ``y`` is the curvilinear RTN residual (SGP4 minus truth, km)
and ``y_hat`` the model's prediction of it. Zero correction (uncorrected SGP4) has
``e = y``. Reported per component as ``|e_R|``, ``|e_T|``, ``|e_N|`` and as the
**curvilinear norm** ``sqrt(e_R^2 + e_T^2 + e_N^2)``.

**These are curvilinear RTN errors, not Cartesian miss distances.** T and N are arcs at
the SGP4 radius (``types.py``), so for along-track errors that are a sizeable fraction
of the orbit the norm is longer than the straight-line distance between the corrected
and the truth position (a chord). At small errors they agree to second order. Miss
distances between two objects are Cartesian, built from corrected positions with the
inverse in ``types.py``, and come with the screening step; nothing here says how a
correction changes a miss distance or a screening decision.

How it is summarised:

* **Statistics** (:data:`STATISTICS`): median, 95th percentile and maximum of the norm,
  and the median of each component's absolute error, over windows at one horizon.
  Quantiles are the inverted-CDF kind (``numpy.quantile(method="inverted_cdf")``: the
  smallest value whose share of windows at or below it reaches q), so the bootstrap's
  weighted version is the same estimator. Plus ``share_worse``: the share of windows
  whose corrected norm is larger than SGP4's own (``|e| > |y|``), the windows a
  correction makes worse; medians alone hide a correction that ruins a few windows.
* **Strata**: all windows, altitude band, solar-activity bin, eccentricity bin.
* **Sets**: ``dev`` (unseen objects, training dates) and ``dev_time`` (unseen objects,
  dates no training window comes near). ``dev_time`` is reported per time block and
  block-averaged (the mean of the four blocks' statistics, so each solar phase counts
  once whatever its window count). ``dev_time`` is the development stand-in for the
  test condition; it is expected to read a little better than test error (methodology,
  Splits).
* **Bootstrap intervals, resampled by object**: objects are drawn with replacement
  (each window weighted by its object's draw count), because windows of one object are
  not independent. 95% percentile intervals.
* **Seeds**: with several training seeds, the reported value is the mean over seeds
  of the statistic, the bootstrap interval is that of the seed mean (each bootstrap
  draw is applied to every seed), and the spread over seeds is reported beside it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

#: Statistics reported per (set, stratum, horizon): name -> (error column, quantile).
#: Error columns: 0 |e_R|, 1 |e_T|, 2 |e_N|, 3 curvilinear norm.
STATISTICS: dict[str, tuple[int, float]] = {
    "median_norm": (3, 0.5),
    "p95_norm": (3, 0.95),
    "max_norm": (3, 1.0),
    "median_abs_r": (0, 0.5),
    "median_abs_t": (1, 0.5),
    "median_abs_n": (2, 0.5),
}

#: Statistics that are not quantiles: name -> description. ``share_worse`` is the
#: (window-weighted) share of windows with ``|e| > |y|`` at the horizon.
SHARE_STATISTICS = ("share_worse",)

#: Reporting horizons: the grid points nearest these (the 199-point grid has no exact
#: 1 h, 1 d or 3 d; first_batch_v5 uses 3,610 s, 85,584 s, 260,064 s and 604,800 s).
REPORT_HORIZONS_S: dict[str, float] = {"1 h": 3600.0, "1 d": 86400.0, "3 d": 259200.0,
                                       "7 d": 604800.0}

#: Strata kinds and the per-window label each reads.
STRATA = ("all", "altitude_band", "solar_activity_bin", "eccentricity_bin")


def residual_errors(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Errors with ``e = y - y_hat``, (W, H, 5).

    Columns: ``|e_R|, |e_T|, |e_N|``, the curvilinear norm ``|e|``, and 1.0 where the
    correction made the window worse than SGP4 (``|e| > |y|``), else 0.0.
    """
    y = np.asarray(targets, dtype=np.float64)
    p = np.asarray(predictions, dtype=np.float64)
    if y.shape != p.shape or y.shape[-1] != 3:
        raise ValueError(f"targets {y.shape} and predictions {p.shape} must match, (..., 3)")
    e = y - p
    norm = np.sqrt(np.sum(e**2, axis=-1, keepdims=True))
    worse = (norm > np.sqrt(np.sum(y**2, axis=-1, keepdims=True))).astype(np.float64)
    return np.concatenate([np.abs(e), norm, worse], axis=-1)


def quantile(values: np.ndarray, q: float) -> float:
    """Inverted-CDF quantile: the smallest value with at least a share q at or below it."""
    return float(np.quantile(np.asarray(values, dtype=np.float64), q, method="inverted_cdf"))


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """The same quantile under each row of integer (or real) weights.

    Args:
        values: (n,).
        weights: (B, n), non-negative; each row a resample.
        q: in (0, 1].

    Returns:
        (B,): for each row, the smallest value whose cumulative weight reaches
        ``q`` times the row's total. With all weights 1 this is :func:`quantile`.
    """
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v, kind="stable")
    w = np.asarray(weights, dtype=np.float64)[:, order]
    cw = np.cumsum(w, axis=1)
    target = q * cw[:, -1:]
    # small tolerance so q * total that is an exact integer is reached exactly
    idx = np.argmax(cw >= target - 1e-9 * np.maximum(cw[:, -1:], 1.0), axis=1)
    return v[order][idx]


def object_bootstrap_weights(norad_id: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Window weights of ``n_boot`` resamples of objects with replacement, (n_boot, W).

    Each resample draws as many objects as there are, uniformly with replacement; a
    window's weight is its object's draw count.
    """
    ids = np.asarray(norad_id)
    uniq, inv = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(uniq.size, np.full(uniq.size, 1.0 / uniq.size), size=n_boot)
    return counts[:, inv].astype(np.int32)


def horizon_indices(dt_s: np.ndarray, wanted: Mapping[str, float] = REPORT_HORIZONS_S
                    ) -> dict[str, int]:
    """Index of the grid horizon nearest each wanted horizon."""
    dt = np.asarray(dt_s, dtype=np.float64)
    return {k: int(np.argmin(np.abs(dt - v))) for k, v in wanted.items()}


@dataclass(frozen=True)
class EvalSet:
    """The windows one evaluation runs on (one split), with the labels the strata read.

    All arrays are per window (W,), except ``targets`` (W, H, 3) and ``dt_s`` (H,).
    """

    name: str
    norad_id: np.ndarray
    altitude_band: np.ndarray
    solar_activity_bin: np.ndarray
    eccentricity_bin: np.ndarray
    time_block: np.ndarray
    targets: np.ndarray
    dt_s: np.ndarray

    @classmethod
    def from_data(cls, data, split: str) -> EvalSet:
        """The ``split`` windows of a :class:`~orbit_correction.dataset.ResidualData`."""
        if split not in ("dev", "dev_time"):
            raise ValueError("evaluation sets are dev and dev_time")
        d = data.only(split)
        return cls(split, d.norad_id, d.altitude_band, d.solar_activity_bin,
                   d.eccentricity_bin, d.time_block, d.targets, d.dt_s)

    def label(self, kind: str) -> np.ndarray:
        if kind == "all":
            return np.full(self.norad_id.shape, "all", dtype=object)
        return getattr(self, kind)


def _stat_rows(errors: list[np.ndarray], weights: np.ndarray, members: np.ndarray,
               h_idx: Mapping[str, int], dt_s: np.ndarray) -> dict[tuple[str, str], tuple]:
    """Point (per seed), and bootstrap draws of the seed mean, for one group of windows."""
    out = {}
    wm = weights[:, members].astype(np.float64)
    tot = wm.sum(axis=1)
    empty = tot == 0  # a resample that drew none of this group's objects: no value
    safe = np.where(empty, 1.0, tot)
    for hk, h in h_idx.items():
        for sname, (col, q) in STATISTICS.items():
            pts = np.array([quantile(e[members, h, col], q) for e in errors])
            boots = np.mean([weighted_quantiles(e[members, h, col], weights[:, members], q)
                             for e in errors], axis=0)
            out[(hk, sname)] = (pts, np.where(empty, np.nan, boots), float(dt_s[h]))
        worse = [e[members, h, 4] for e in errors]
        pts = np.array([float(np.mean(v)) for v in worse])
        boots = np.mean([(wm @ v) / safe for v in worse], axis=0)
        out[(hk, "share_worse")] = (pts, np.where(empty, np.nan, boots), float(dt_s[h]))
    return out


def evaluate(es: EvalSet, predictions: Sequence[np.ndarray], *, model: str,
             n_boot: int = 500, seed: int = 0,
             horizons: Mapping[str, float] = REPORT_HORIZONS_S) -> list[dict]:
    """Every statistic, stratum and horizon for one model on one evaluation set.

    Args:
        es: the evaluation set.
        predictions: one (W, H, 3) array per training seed (one array for a
            deterministic baseline).
        model: name recorded in each row.
        n_boot: bootstrap resamples (by object).
        seed: bootstrap seed. The same seed gives the same resamples for every model,
            so models are compared on the same draws.
        horizons: reporting horizons (nearest grid points are used).

    Returns:
        Rows (dicts): ``model``, ``set`` (``dev``, ``dev_time``), ``scope`` (``all``,
        ``block:<phase>`` or ``block_mean`` for ``dev_time``), ``stratum_kind``,
        ``stratum``, ``horizon``, ``dt_s``, ``n_windows``, ``n_objects``, ``statistic``,
        ``value`` (mean over seeds), ``seed_sd`` (0 for one seed), ``n_seeds``,
        ``ci_lo``, ``ci_hi`` (95%, of the seed mean), ``n_blocks`` (``dev_time``
        block mean: the blocks holding the stratum, averaged over; a stratum absent
        from a block, such as the >=150 sfu bin in the solar-minimum block, is
        averaged over the blocks that hold it).
    """
    errors = [residual_errors(es.targets, p) for p in predictions]
    weights = object_bootstrap_weights(es.norad_id, n_boot, seed)
    h_idx = horizon_indices(es.dt_s, horizons)
    scopes: list[tuple[str, np.ndarray]] = [("all", np.ones(es.norad_id.shape, dtype=bool))]
    blocks = sorted(set(es.time_block.tolist()) - {""}) if es.name == "dev_time" else []
    scopes += [(f"block:{b}", es.time_block == b) for b in blocks]

    rows = []
    for kind in STRATA:
        labels = es.label(kind)
        for stratum in sorted(set(labels.tolist())):
            in_stratum = labels == stratum
            per_block = {}
            for scope, in_scope in scopes:
                members = np.flatnonzero(in_stratum & in_scope)
                if members.size == 0:
                    continue
                res = _stat_rows(errors, weights, members, h_idx, es.dt_s)
                if scope.startswith("block:"):
                    per_block[scope] = res
                rows += _rows(model, es, scope, kind, stratum, members, res)
            if per_block:
                mean_res = {k: (np.mean([per_block[s][k][0] for s in per_block], axis=0),
                                np.mean([per_block[s][k][1] for s in per_block], axis=0),
                                per_block[next(iter(per_block))][k][2])
                            for k in next(iter(per_block.values()))}
                members = np.flatnonzero(in_stratum & (es.time_block != ""))
                rows += _rows(model, es, "block_mean", kind, stratum, members, mean_res,
                              n_blocks=len(per_block))
    return rows


def compare(es: EvalSet, preds_a: Sequence[np.ndarray], preds_b: Sequence[np.ndarray], *,
            statistic: str = "median_norm", kinds: Sequence[str] = ("all", "altitude_band"),
            n_boot: int = 500, seed: int = 0,
            horizons: Mapping[str, float] = REPORT_HORIZONS_S) -> list[dict]:
    """Paired ratio of one statistic, model B over model A, on the same bootstrap draws.

    For each stratum and horizon: ``ratio = stat_B / stat_A`` (seed means; block means
    on ``dev_time``), with a 95% interval from the same object resamples applied to
    both, so the interval is of the ratio itself and not two overlapping intervals.
    A ratio below 1 means B's error is smaller.
    """
    col, q = STATISTICS[statistic]
    ea = [residual_errors(es.targets, p) for p in preds_a]
    eb = [residual_errors(es.targets, p) for p in preds_b]
    weights = object_bootstrap_weights(es.norad_id, n_boot, seed)
    h_idx = horizon_indices(es.dt_s, horizons)
    use_blocks = es.name == "dev_time"
    groups = sorted(set(es.time_block.tolist()) - {""}) if use_blocks else [None]
    out = []
    for kind in kinds:
        labels = es.label(kind)
        for stratum in sorted(set(labels.tolist())):
            for hk, h in h_idx.items():
                pa_, pb_, ba, bb = [], [], [], []
                for g in groups:
                    m = np.flatnonzero((labels == stratum)
                                       & ((es.time_block == g) if g else True))
                    if m.size == 0:
                        break
                    pa_.append(np.mean([quantile(e[m, h, col], q) for e in ea]))
                    pb_.append(np.mean([quantile(e[m, h, col], q) for e in eb]))
                    ba.append(np.mean([weighted_quantiles(e[m, h, col], weights[:, m], q)
                                       for e in ea], axis=0))
                    bb.append(np.mean([weighted_quantiles(e[m, h, col], weights[:, m], q)
                                       for e in eb], axis=0))
                else:
                    a_val, b_val = float(np.mean(pa_)), float(np.mean(pb_))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        boots = np.mean(bb, axis=0) / np.mean(ba, axis=0)
                    lo, hi = np.nanquantile(boots, [0.025, 0.975])
                    out.append({"set": es.name, "scope": "block_mean" if use_blocks else "all",
                                "stratum_kind": kind, "stratum": str(stratum), "horizon": hk,
                                "statistic": statistic, "a": a_val, "b": b_val,
                                "ratio": b_val / a_val if a_val else float("nan"),
                                "ci_lo": float(lo), "ci_hi": float(hi)})
    return out


def _rows(model, es, scope, kind, stratum, members, res, n_blocks: int = 1) -> list[dict]:
    out = []
    n_obj = int(np.unique(es.norad_id[members]).size)
    for (hk, sname), (pts, boots, dt) in res.items():
        # resamples that drew none of the group's objects carry NaN and are left out
        lo, hi = np.nanquantile(boots, [0.025, 0.975])
        out.append({
            "model": model, "set": es.name, "scope": scope, "stratum_kind": kind,
            "stratum": str(stratum), "horizon": hk, "dt_s": dt,
            "n_windows": int(members.size), "n_objects": n_obj, "n_blocks": n_blocks,
            "statistic": sname,
            "value": float(np.mean(pts)), "seed_sd": float(np.std(pts, ddof=1)) if pts.size > 1
            else 0.0, "n_seeds": int(pts.size), "ci_lo": float(lo), "ci_hi": float(hi),
        })
    return out


def horizon_curves(es: EvalSet, predictions: Sequence[np.ndarray], *, model: str,
                   kind: str = "altitude_band", statistic: str = "median_norm") -> list[dict]:
    """One statistic at every grid horizon, per stratum (seed mean, no intervals).

    For error-against-horizon figures. ``dev_time`` curves are block-averaged.
    """
    col, q = STATISTICS[statistic]
    errors = [residual_errors(es.targets, p) for p in predictions]
    labels = es.label(kind)
    blocks = sorted(set(es.time_block.tolist()) - {""}) if es.name == "dev_time" else [None]
    out = []
    for stratum in sorted(set(labels.tolist())):
        vals = []
        for b in blocks:
            m = (labels == stratum) & ((es.time_block == b) if b else True)
            if not np.any(m):
                continue
            vals.append([[quantile(e[m, h, col], q) for h in range(es.dt_s.size)]
                         for e in errors])
        curve = np.mean(np.mean(vals, axis=0), axis=0)
        out.append({"model": model, "set": es.name, "stratum_kind": kind,
                    "stratum": str(stratum), "statistic": statistic,
                    "dt_s": es.dt_s.tolist(), "value": curve.tolist()})
    return out


def select(rows: Sequence[dict], **match) -> list[dict]:
    """Rows whose fields equal every given value."""
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


def _fmt(x: float) -> str:
    if x == 0 or not np.isfinite(x):
        return f"{x:g}"
    a = abs(x)
    if a >= 1000:
        return f"{x:,.0f}"
    if a >= 1:
        return f"{x:.3g}"
    return f"{x:.2g}"


def cell(row: dict) -> str:
    """``value ± seed sd [ci_lo, ci_hi]`` as a compact table cell."""
    s = _fmt(row["value"])
    if row["n_seeds"] > 1:
        s += f" ± {_fmt(row['seed_sd'])}"
    return s + f" [{_fmt(row['ci_lo'])}, {_fmt(row['ci_hi'])}]"


def markdown_table(rows: Sequence[dict], *, models: Sequence[str], set_name: str, scope: str,
                   kind: str, statistic: str = "median_norm",
                   horizons: Sequence[str] = tuple(REPORT_HORIZONS_S)) -> str:
    """Models as columns, (stratum, horizon) as rows, one statistic, as markdown."""
    strata = sorted({r["stratum"] for r in rows if r["set"] == set_name and r["scope"] == scope
                     and r["stratum_kind"] == kind})
    head = "| stratum | horizon | n windows | " + " | ".join(models) + " |"
    lines = [head, "|" + "---|" * (3 + len(models))]
    for st in strata:
        for hk in horizons:
            got = {r["model"]: r for r in select(rows, set=set_name, scope=scope,
                                                  stratum_kind=kind, stratum=st, horizon=hk,
                                                  statistic=statistic)}
            if not got:
                continue
            first = next(iter(got.values()))
            n = str(first["n_windows"])
            if scope == "block_mean" and first.get("n_blocks", 4) < 4:
                n += f" ({first['n_blocks']} blocks)"
            lines.append(f"| {st} | {hk} | {n} | "
                         + " | ".join(cell(got[m]) if m in got else "" for m in models) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Experiment records
# --------------------------------------------------------------------------------------


def software_record() -> dict:
    """Code and environment of a training or evaluation run, for its record.

    Code: ``generation.code_provenance`` (commit, uncommitted changes, untracked files
    under src/, scripts/ and config/). Environment: Python and package versions, and
    the GPU when PyTorch is installed.
    """
    import platform
    from importlib import metadata

    from orbit_correction import generation

    pk = {}
    for name in ("numpy", "pyarrow", "torch", "nvidia-physicsnemo"):
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pk[name] = None
    gpu = None
    if pk["torch"]:
        import torch

        if torch.cuda.is_available():
            gpu = {"name": torch.cuda.get_device_name(0),
                   "capability": list(torch.cuda.get_device_capability(0)),
                   "cuda": torch.version.cuda}
    return {"code": generation.code_provenance(), "python": platform.python_version(),
            "packages": pk, "gpu": gpu}


def write_run(out_dir, record: dict, predictions: Mapping[str, np.ndarray] | None = None) -> None:
    """Write one run's ``record.json`` (and its predictions, float32 ``.npz``) to ``out_dir``.

    ``record`` should carry at least: ``experiment``, ``run``, ``model``, ``config``,
    ``seed``, ``data`` (``RunInfo.record()``), ``software`` (:func:`software_record`)
    and ``metrics``. Predictions are keyed by set name, (W, H, 3) km, in the set's
    window order, so a run can be re-scored without retraining.
    """
    import json
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if predictions:
        np.savez_compressed(out / "predictions.npz",
                            **{k: np.asarray(v, dtype=np.float32) for k, v in predictions.items()})
        record = {**record, "predictions_file": "predictions.npz"}
    tmp = out / "record.json.tmp"
    tmp.write_text(json.dumps(record, indent=1, default=_json_default))
    tmp.replace(out / "record.json")


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
