"""Train the plain PyTorch MLP under each target scaling, with seeds, and compare them.

    uv run --group model python scripts/train_mlp.py \\
        --run data/derived/residuals/first_batch_v5 \\
        --out data/derived/models/scaling_comparison \\
        --scalings raw_km band_horizon asinh horizon_norm --seeds 0 1 2

For each scaling (``dataset.TARGET_SCALINGS``) and seed: hold out a seeded 10% of the
train objects for early stopping, fit the input encoder and the target scaler on the
rest, train the network (``baselines.TrainConfig``: step cap, learning-rate cuts and
stopping on the held-out objects' loss, best checkpoint kept; ``dev`` and ``dev_time``
are only scored, never used to stop or to choose a checkpoint), predict ``dev`` and
``dev_time``, and write the run's record and predictions to ``<out>/<scaling>_seed<k>/``.
Then score each scaling with all its seeds together (seed mean, spread over seeds,
bootstrap interval of the seed mean, objects resampled) beside the non-network
baselines, and write ``report.md`` (with each run's stopping step and whether it hit the
cap) and ``summary.json``.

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
    rows, preds = [], {}
    for s in sets:
        preds[s] = data.only(s).predict(model)
        rows += E.evaluate(E.EvalSet.from_data(data, s), [preds[s]], model=f"mlp_{scaling}",
                           n_boot=n_boot, seed=boot_seed)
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


def fit_part_range(train: D.ResidualData, out: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The train-target range of a run's fitting part (its train windows minus its
    early-stopping objects, recomputed from the seed and fraction in its record)."""
    rec = json.loads((out / name / "record.json").read_text())
    frac, seed = rec["config"]["val_fraction"], rec["seed"]
    fit = train.select(~D.object_holdout(train.norad_id, frac, seed)) if frac > 0 else train
    return B.target_range(fit)


def pooled_rows(data: D.ResidualData, runs: dict[str, tuple[D.ResidualData, list[str]]],
                out: Path, *, n_boot: int, boot_seed: int) -> list[dict]:
    """Score each model from its runs' saved predictions, seeds pooled, raw and clamped.

    ``runs`` maps a model label to (its train windows, its run names, one per seed).
    Each label is scored as is and as ``<label>_clamped`` (predictions clipped to the
    run's fitting-part target range, ``baselines.clamp_rtn``).
    """
    rows = []
    for label, (train, names) in runs.items():
        preds = [load_predictions(out, n) for n in names]
        ranges = [fit_part_range(train, out, n) for n in names]
        for s in TB.SETS:
            es = E.EvalSet.from_data(data, s)
            raw = [p[s] for p in preds]
            rows += E.evaluate(es, raw, model=label, n_boot=n_boot, seed=boot_seed)
            clamped = [B.clamp_rtn(p, lo, hi) for p, (lo, hi) in zip(raw, ranges, strict=True)]
            rows += E.evaluate(es, clamped, model=f"{label}_clamped", n_boot=n_boot,
                               seed=boot_seed)
    return rows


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
    p.add_argument("--scalings", nargs="+", default=list(D.TARGET_SCALINGS),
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
    rows = []
    for name, model in TB.baseline_models(train).items():
        rows += TB.score(data, model, name, n_boot=a.n_boot, boot_seed=a.boot_seed)[0]
    runs = {f"mlp_{s}": (train, [f"{s}_seed{k}" for k in a.seeds]) for s in a.scalings}
    rows += pooled_rows(data, runs, a.out, n_boot=a.n_boot, boot_seed=a.boot_seed)
    (a.out / "summary.json").write_text(json.dumps(rows))
    (a.out / "scored_with.json").write_text(json.dumps(software, indent=1))
    models = ["zero", "drift_band_solar_ecc_median"] + [
        m for s in a.scalings for m in (f"mlp_{s}", f"mlp_{s}_clamped")]
    lines = [f"# Plain MLP, target scalings compared, on {data.info.run_id}", ""]
    lines += [f"- {c}" for c in TB.CAVEATS] + [
        f"- Train windows {train.n_windows}; seeds {a.seeds}; config {cfg.record()}; "
        f"misfit mode {a.misfit}.",
        "- `_clamped`: the same runs' predictions clipped per component to the range of "
        "their fitting part's train targets (post hoc; evidence only).", ""]
    lines += stopping_table(a.out, [n for _, ns in runs.values() for n in ns])
    lines += TB.report_sections(rows, models)
    (a.out / "report.md").write_text("\n".join(lines))
    print(f"wrote {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
