"""Train the plain PyTorch MLP under one or more target scalings, with seeds, and compare them.

    uv run --group model python scripts/train_mlp.py \\
        --run data/derived/residuals/first_batch_v5 \\
        --out data/derived/models/scaling_comparison \\
        --scalings raw_km band_horizon asinh horizon_norm --seeds 0 1 2

``--scalings`` defaults to ``asinh`` (``dataset.DEFAULT_SCALING``); the others stay
selectable. For each scaling (``dataset.TARGET_SCALINGS``) and seed: hold out a seeded
10% of the train objects for early stopping, fit the input encoder, the target scaler
and the prediction clip on the rest, train the network (``baselines.TrainConfig``: step
cap, learning-rate cuts and stopping on the held-out objects' loss, best checkpoint
kept; ``dev`` and ``dev_time`` are only scored, never used to stop or to choose a
checkpoint), predict ``dev`` and ``dev_time`` with the clip off (the network's own
output, saved so any clip can be applied later), and write the run's record and predictions to
``<out>/<scaling>_seed<k>/``. Then score each scaling with all its seeds together (seed
mean, spread over seeds, bootstrap interval of the seed mean, objects resampled) raw
and under each clip granularity (``dataset.CLIP_GRANULARITIES``: ``_clip_global``,
``_clip_band_horizon``, each fitted on the run's fitting part), beside the non-network
baselines, and write ``report.md`` (with each run's stopping step and whether it hit the
cap, and a table per scaling comparing the clips) and ``summary.json``.

``--rescore`` trains nothing: it scores the runs already in ``--out`` from their saved
predictions (CPU only).

``--train-windows N`` trains on a nested subset of N train windows (by window,
``dataset.nested_window_subsets`` with ``--subset-seed``); the scalings are then fitted
on that subset only. The learning curve (``scripts/learning_curve.py``) uses it.

Reads train, dev and dev_time rows only (``dataset.load_residual_run``). Never imports
Orekit or JPype. Errors are curvilinear RTN, not Cartesian miss distances.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_baselines as TB  # noqa: E402

from orbit_correction import baselines as B  # noqa: E402
from orbit_correction import dataset as D  # noqa: E402
from orbit_correction import evaluation as E  # noqa: E402


def train_subset(train: D.ResidualData, n: int | None, subset_seed: int) -> D.ResidualData:
    """All train windows, or the nested subset of ``n`` of them for ``subset_seed``."""
    if n is None or n >= train.n_windows:
        return train
    return train.select(D.nested_window_subsets(train, [n], subset_seed)[n])


def train_one(data: D.ResidualData, train: D.ResidualData, scaling: str, seed: int,
              cfg: B.TrainConfig, out: Path, *, device: str, n_boot: int, boot_seed: int,
              software: dict, name: str, extra: dict | None = None,
              sets=TB.SETS) -> dict[str, np.ndarray]:
    """Train one network, score it per set, write its run; return its predictions per set."""
    import torch

    t0 = time.perf_counter()
    ids_digest = hashlib.sha256(np.sort(train.window_index).tobytes()).hexdigest()
    model, log = B.fit_mlp(train, scaling, cfg, seed=seed, device=device)
    model.clip_enabled = False  # save the network's own output; clips are applied below
    clips = fit_clips(fit_part(train, cfg.val_fraction, seed))
    rows, preds = [], {}
    for s in sets:
        d = data.only(s)
        preds[s] = d.predict(model)
        es = E.EvalSet.from_data(data, s)
        for variant, p in clip_variants(d, preds[s], clips).items():
            rows += E.evaluate(es, [p], model=f"mlp_{scaling}{variant}", n_boot=n_boot,
                               seed=boot_seed)
    E.write_run(out / name, {
        "experiment": out.name, "run": name, "model": "plain_mlp", "scaling": scaling,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "config": cfg.record(), "seed": seed, "data": data.info.record(),
        "misfit": data.misfit_mode, "software": software,
        "train_windows": train.n_windows, "train_window_index_sha256": ids_digest,
        "training": log, "metrics": rows, **(extra or {}),
    }, preds)
    print(f"{name}: {train.n_windows} train windows ({log['fit_windows']} fit, "
          f"{log['val_windows']} validation), stopped at step {log['stop_step']} (best "
          f"{log['best_step']}, cap hit: {log['hit_step_cap']}), best validation loss "
          f"{log['best_val_loss']}, train {log['train_wall_s']:.0f} s, "
          f"total {time.perf_counter() - t0:.0f} s", flush=True)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return preds


def run_scaling(data: D.ResidualData, train: D.ResidualData, scaling: str, seeds: list[int],
                cfg: B.TrainConfig, out: Path, *, device: str, n_boot: int, boot_seed: int,
                software: dict, sets=TB.SETS) -> dict[str, list[np.ndarray]]:
    """Train one scaling for every seed (each run written); return the predictions."""
    preds: dict[str, list[np.ndarray]] = {s: [] for s in sets}
    for seed in seeds:
        got = train_one(data, train, scaling, seed, cfg, out, device=device, n_boot=n_boot,
                        boot_seed=boot_seed, software=software, name=f"{scaling}_seed{seed}",
                        sets=sets)
        for s in sets:
            preds[s].append(got[s])
    return preds


def add_train_args(p: argparse.ArgumentParser) -> None:
    d = B.TrainConfig()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=d.steps, help="step cap")
    p.add_argument("--batch", type=int, default=d.batch)
    p.add_argument("--hidden", type=int, default=d.hidden)
    p.add_argument("--layers", type=int, default=d.layers)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--val-fraction", type=float, default=d.val_fraction)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--misfit", choices=D.MISFIT_MODES, default="keep")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--device", default="cuda")


def config_from(a: argparse.Namespace) -> B.TrainConfig:
    return B.TrainConfig(hidden=a.hidden, layers=a.layers, lr=a.lr, steps=a.steps,
                         batch=a.batch, val_fraction=a.val_fraction, eval_every=a.eval_every,
                         patience=a.patience)


def load_predictions(out: Path, name: str) -> dict[str, np.ndarray]:
    """A run's saved predictions per set, (W, H, 3) km, as float64."""
    with np.load(out / name / "predictions.npz") as z:
        return {k: z[k].astype(np.float64) for k in z.files}


#: Scored variants of a network's predictions: raw, then one per clip granularity.
VARIANTS = ("", *(f"_clip_{g}" for g in D.CLIP_GRANULARITIES))


def fit_part(train: D.ResidualData, val_fraction: float, seed: int) -> D.ResidualData:
    """A run's fitting part: its train windows minus its early-stopping objects."""
    if val_fraction > 0:
        return train.select(~D.object_holdout(train.norad_id, val_fraction, seed))
    return train


def recorded_config(out: Path, name: str) -> dict:
    """The training config a saved run was trained with (its record), for reports."""
    return json.loads((out / name / "record.json").read_text())["config"]


def recorded_fit_part(train: D.ResidualData, out: Path, name: str) -> D.ResidualData:
    """The fitting part of a saved run, recomputed from the seed and fraction in its record."""
    rec = json.loads((out / name / "record.json").read_text())
    return fit_part(train, rec["config"]["val_fraction"], rec["seed"])


def fit_clips(fit: D.ResidualData) -> dict[str, D.TargetClip]:
    """One clip per granularity, fitted on a run's fitting part (as ``fit_mlp`` does)."""
    band = D.altitude_band_index(fit.static_column("mean_motion_rev_per_day"),
                                 fit.static_column("eccentricity"), D.default_band_edges())
    return {g: D.TargetClip(g).fit(fit, band) for g in D.CLIP_GRANULARITIES}


def clip_variants(d: D.ResidualData, pred: np.ndarray, clips: dict[str, D.TargetClip]
                  ) -> dict[str, np.ndarray]:
    """Raw predictions on ``d``'s windows and each clipped variant, keyed as :data:`VARIANTS`."""
    out = {"": pred}
    for g, clip in clips.items():
        out[f"_clip_{g}"] = clip.apply_windows(d, pred)
    return out


def pooled_rows(data: D.ResidualData, runs: dict[str, tuple[D.ResidualData, list[str]]],
                out: Path, *, n_boot: int, boot_seed: int
                ) -> tuple[list[dict], dict[str, dict[str, list[np.ndarray]]]]:
    """Score each model from its runs' saved predictions, seeds pooled, raw and clipped.

    ``runs`` maps a model label to (its train windows, its run names, one per seed).
    Each label is scored as is and as ``<label>_clip_<granularity>`` for every clip
    granularity, each run's clip fitted on its own fitting part. Also returns the
    predictions scored, by model and set (one array per seed).
    """
    rows, scored = [], {}
    for label, (train, names) in runs.items():
        preds = [load_predictions(out, n) for n in names]
        clips = [fit_clips(recorded_fit_part(train, out, n)) for n in names]
        for s in TB.SETS:
            es = E.EvalSet.from_data(data, s)
            d = data.only(s)
            per_seed = [clip_variants(d, p[s], c) for p, c in zip(preds, clips, strict=True)]
            for variant in VARIANTS:
                got = [v[variant] for v in per_seed]
                scored.setdefault(f"{label}{variant}", {})[s] = got
                rows += E.evaluate(es, got, model=f"{label}{variant}", n_boot=n_boot,
                                   seed=boot_seed)
    return rows, scored


#: The horizons and statistics of the clip comparison.
CLIP_HORIZONS = ("1 h", "1 d", "7 d")
CLIP_STATISTICS = (("median_norm", "median norm, km"), ("p95_norm", "95th percentile, km"),
                   ("max_norm", "largest norm, km"),
                   ("share_worse", "share of windows made worse than SGP4"))


def clip_sections(rows: list[dict], label: str) -> list[str]:
    """One model raw and under each clip: dev_time block mean and dev, by altitude band."""
    models = [f"{label}{v}" for v in VARIANTS]
    out = []
    for s, scope in (("dev_time", "block_mean"), ("dev", "all")):
        for stat, what in CLIP_STATISTICS:
            out += [f"### Clip comparison, {label}: {s} ({scope}), by altitude band ({what})", "",
                    E.markdown_table(rows, models=models, set_name=s, scope=scope,
                                     kind="altitude_band", statistic=stat,
                                     horizons=CLIP_HORIZONS), ""]
    return out


def stopping_table(out: Path, names: list[str]) -> list[str]:
    lines = ["### Early stopping per run", "",
             "| run | fit windows | validation windows | stop step | best step | "
             "best validation loss | hit the step cap |", "|---|---|---|---|---|---|---|"]
    for name in names:
        t = json.loads((out / name / "record.json").read_text())["training"]
        bvl = "" if t["best_val_loss"] is None else f"{t['best_val_loss']:.4g}"
        lines.append(f"| {name} | {t['fit_windows']} | {t['val_windows']} | "
                     f"{t['stop_step']} | {t['best_step']} | {bvl} | {t['hit_step_cap']} |")
    return lines + [""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_train_args(p)
    p.add_argument("--scalings", nargs="+", default=[D.DEFAULT_SCALING],
                   choices=list(D.TARGET_SCALINGS))
    p.add_argument("--train-windows", type=int, default=None)
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--rescore", action="store_true",
                   help="don't train: score the runs already in --out from their predictions")
    a = p.parse_args()

    cfg = config_from(a)
    data = D.load_residual_run(a.run, misfit=a.misfit)
    train = train_subset(data.only("train"), a.train_windows, a.subset_seed)
    software = E.software_record()
    if not a.rescore:
        for scaling in a.scalings:
            run_scaling(data, train, scaling, a.seeds, cfg, a.out, device=a.device,
                        n_boot=a.n_boot, boot_seed=a.boot_seed, software=software)
    rows, scored = [], {}
    for name, model in TB.baseline_models(train).items():
        got_rows, got = TB.score(data, model, name, n_boot=a.n_boot, boot_seed=a.boot_seed)
        rows += got_rows
        scored[name] = {s: [got[s]] for s in TB.SETS}
    runs = {f"mlp_{s}": (train, [f"{s}_seed{k}" for k in a.seeds]) for s in a.scalings}
    got_rows, got = pooled_rows(data, runs, a.out, n_boot=a.n_boot, boot_seed=a.boot_seed)
    rows += got_rows
    scored.update(got)
    (a.out / "summary.json").write_text(json.dumps(rows))
    first = f"{a.scalings[0]}_seed{a.seeds[0]}"
    cfg_rec = recorded_config(a.out, first)  # as trained, also when only rescoring
    (a.out / "scored_with.json").write_text(json.dumps(software, indent=1))
    models = list(TB.HEADLINE_BASELINES) + [f"mlp_{s}{v}" for s in a.scalings
                                            for v in VARIANTS]
    lines = [f"# Plain MLP, target scalings compared, on {data.info.run_id}", ""]
    lines += [f"- {c}" for c in TB.CAVEATS] + [
        f"- Train windows {train.n_windows}; seeds {a.seeds}; config {cfg_rec}; "
        f"misfit mode {a.misfit}.",
        "- `_clip_global`: the same runs' predictions clipped per component to the range of "
        "their fitting part's train targets; `_clip_band_horizon`: to the range per altitude "
        "band, horizon and component (interpolated in log dt between grid horizons). No "
        "suffix: the network's own output.", ""]
    lines += stopping_table(a.out, [n for _, ns in runs.values() for n in ns])
    lines += TB.report_sections(rows, models)
    for s in a.scalings:
        lines += clip_sections(rows, f"mlp_{s}")
    lines += TB.ratio_section(data, scored, [("sgp4_bstar0", f"mlp_{s}_clip_{D.DEFAULT_CLIP}")
                                             for s in a.scalings],
                              n_boot=a.n_boot, boot_seed=a.boot_seed)
    (a.out / "report.md").write_text("\n".join(lines))
    print(f"wrote {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
