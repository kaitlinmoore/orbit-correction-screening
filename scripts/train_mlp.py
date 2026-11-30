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
                software: dict, sets=TB.SETS) -> tuple[list[dict], dict[str, list]]:
    """Train one scaling for every seed; return the seeds-pooled rows and the predictions."""
    preds: dict[str, list[np.ndarray]] = {s: [] for s in sets}
    for seed in seeds:
        got = train_one(data, train, scaling, seed, cfg, out, device=device, n_boot=n_boot,
                        boot_seed=boot_seed, software=software, name=f"{scaling}_seed{seed}",
                        sets=sets)
        for s in sets:
            preds[s].append(got[s])
    pooled = []
    for s in sets:
        pooled += E.evaluate(E.EvalSet.from_data(data, s), preds[s], model=f"mlp_{scaling}",
                             n_boot=n_boot, seed=boot_seed)
    return pooled, preds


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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_train_args(p)
    p.add_argument("--scalings", nargs="+", default=list(D.TARGET_SCALINGS),
                   choices=list(D.TARGET_SCALINGS))
    p.add_argument("--train-windows", type=int, default=None)
    p.add_argument("--subset-seed", type=int, default=0)
    a = p.parse_args()

    cfg = config_from(a)
    data = D.load_residual_run(a.run, misfit=a.misfit)
    train = train_subset(data.only("train"), a.train_windows, a.subset_seed)
    software = E.software_record()
    rows = []
    for name, model in TB.baseline_models(train).items():
        rows += TB.score(data, model, name, n_boot=a.n_boot, boot_seed=a.boot_seed)[0]
    for scaling in a.scalings:
        rows += run_scaling(data, train, scaling, a.seeds, cfg, a.out, device=a.device,
                            n_boot=a.n_boot, boot_seed=a.boot_seed, software=software)[0]
    (a.out / "summary.json").write_text(json.dumps(rows))
    models = ["zero", "drift_band_solar_ecc"] + [f"mlp_{s}" for s in a.scalings]
    lines = [f"# Plain MLP, target scalings compared, on {data.info.run_id}", ""]
    lines += [f"- {c}" for c in TB.CAVEATS] + [
        f"- Train windows {train.n_windows}; seeds {a.seeds}; config {cfg.record()}; "
        f"misfit mode {a.misfit}.", ""]
    lines += ["### Early stopping per run", "",
              "| run | fit windows | validation windows | stop step | best step | "
              "best validation loss | hit the step cap |", "|---|---|---|---|---|---|---|"]
    for scaling in a.scalings:
        for seed in a.seeds:
            t = json.loads((a.out / f"{scaling}_seed{seed}" / "record.json").read_text())
            t = t["training"]
            bvl = "" if t["best_val_loss"] is None else f"{t['best_val_loss']:.4g}"
            lines.append(f"| {scaling}_seed{seed} | {t['fit_windows']} | {t['val_windows']} | "
                         f"{t['stop_step']} | {t['best_step']} | {bvl} | {t['hit_step_cap']} |")
    lines += [""] + TB.report_sections(rows, models)
    (a.out / "report.md").write_text("\n".join(lines))
    print(f"wrote {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
