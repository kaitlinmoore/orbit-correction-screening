"""Learning curve of the plain MLP on the time-held-out development set.

    uv run --group model python scripts/learning_curve.py \\
        --run data/derived/residuals/first_batch_v5 \\
        --out data/derived/models/learning_curve \\
        --scaling asinh --sizes 5000 10000 25000 all --seeds 0 1 2

For each train size and seed: a nested subset of train windows (by window;
``dataset.nested_window_subsets`` with the seed as the subset seed, so each seed's sizes
are nested and different seeds draw different subsets), the scalings fitted on that
subset only (minus its early-stopping objects), the same training recipe, step cap and
early-stopping rule at every size, then ``dev_time``
(per block and block-averaged) and ``dev`` scored with bootstrap intervals by object.
``all`` is every train window. Each run is recorded under ``<out>/n<size>_seed<k>/``.

The question it answers (planning package, training volume): is ``dev_time`` error still
clearly falling at the full size? The report gives, per altitude band and horizon, the
paired ratio of the full size's error to the next size's (same bootstrap draws for both,
``evaluation.compare``); an interval wholly below 1 means the error still falls between
those sizes. Reads train, dev and dev_time rows only. Never imports Orekit or JPype.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_baselines as TB  # noqa: E402
import train_mlp as TM  # noqa: E402

from orbit_correction import dataset as D  # noqa: E402
from orbit_correction import evaluation as E  # noqa: E402


def parse_sizes(values: list[str], n_train: int) -> list[int]:
    """Sizes as integers, ``all`` meaning every train window; sorted, unique."""
    out = {n_train if v == "all" else int(v) for v in values}
    if any(n <= 0 or n > n_train for n in out):
        raise SystemExit(f"sizes must be in 1..{n_train} (or 'all')")
    return sorted(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    TM.add_train_args(p)
    p.add_argument("--scaling", required=True, choices=list(D.TARGET_SCALINGS))
    p.add_argument("--sizes", nargs="+", default=["5000", "10000", "25000", "all"])
    a = p.parse_args()

    cfg = TM.config_from(a)
    data = D.load_residual_run(a.run, misfit=a.misfit)
    train_all = data.only("train")
    sizes = parse_sizes(a.sizes, train_all.n_windows)
    software = E.software_record()
    subsets = {seed: D.nested_window_subsets(train_all, sizes, seed) for seed in a.seeds}
    preds = {n: {s: [] for s in TB.SETS} for n in sizes}
    stops = []
    for n in sizes:
        for seed in a.seeds:
            train = train_all.select(subsets[seed][n])
            got = TM.train_one(data, train, a.scaling, seed, cfg, a.out, device=a.device,
                               n_boot=a.n_boot, boot_seed=a.boot_seed, software=software,
                               name=f"n{n}_seed{seed}",
                               extra={"learning_curve": {"size": n, "subset_seed": seed,
                                                         "sizes": sizes}})
            for s in TB.SETS:
                preds[n][s].append(got[s])
            rec = json.loads((a.out / f"n{n}_seed{seed}" / "record.json").read_text())
            t = rec["training"]
            stops.append({"size": n, "seed": seed, "fit_windows": t["fit_windows"],
                          "val_windows": t["val_windows"], "stop_step": t["stop_step"],
                          "best_step": t["best_step"], "best_val_loss": t["best_val_loss"],
                          "hit_step_cap": t["hit_step_cap"]})

    rows, ratios = [], []
    for n in sizes:
        for s in TB.SETS:
            rows += E.evaluate(E.EvalSet.from_data(data, s), preds[n][s], model=f"n{n}",
                               n_boot=a.n_boot, seed=a.boot_seed)
    for s in TB.SETS:
        es = E.EvalSet.from_data(data, s)
        for small, big in zip(sizes[:-1], sizes[1:], strict=True):
            for r in E.compare(es, preds[small][s], preds[big][s], n_boot=a.n_boot,
                               seed=a.boot_seed):
                ratios.append({**r, "a_size": small, "b_size": big})
    (a.out / "summary.json").write_text(json.dumps({"rows": rows, "ratios": ratios,
                                                    "sizes": sizes, "stopping": stops}))

    models = [f"n{n}" for n in sizes]
    lines = [f"# Learning curve, plain MLP ({a.scaling}), on {data.info.run_id}", ""]
    lines += [f"- {c}" for c in TB.CAVEATS] + [
        f"- Sizes (train windows) {sizes}, nested per seed; seeds {a.seeds}; config "
        f"{cfg.record()}; same recipe and step cap at every size (each size includes its "
        f"{cfg.val_fraction:.0%} early-stopping objects); misfit mode {a.misfit}.", ""]
    lines += ["### Early stopping per run", "",
              "| size | seed | fit windows | validation windows | stop step | best step | "
              "best validation loss | hit the step cap |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['size']} | {r['seed']} | {r['fit_windows']} | {r['val_windows']} | "
              f"{r['stop_step']} | {r['best_step']} | {r['best_val_loss']:.4g} | "
              f"{r['hit_step_cap']} |" for r in stops] + [""]
    for s, scope in (("dev_time", "block_mean"), ("dev", "all")):
        for stat in ("median_norm", "p95_norm"):
            lines += [f"### {s} ({scope}), by altitude band ({stat}, km)", "",
                      E.markdown_table(rows, models=models, set_name=s, scope=scope,
                                       kind="altitude_band", statistic=stat), ""]
        lines += [f"### {s} ({scope}), all windows (median_norm, km)", "",
                  E.markdown_table(rows, models=models, set_name=s, scope=scope, kind="all"), ""]
    lines += ["### Paired ratio of median norm, larger size over the next smaller one", "",
              "Below 1: error still falls. Interval from the same object resamples for both.",
              "", "| set | sizes | stratum | horizon | smaller | larger | ratio [95%] |",
              "|---|---|---|---|---|---|---|"]
    for r in ratios:
        lines.append(f"| {r['set']} | {r['a_size']} -> {r['b_size']} | {r['stratum']} | "
                     f"{r['horizon']} | {E._fmt(r['a'])} | {E._fmt(r['b'])} | "
                     f"{r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] |")
    (a.out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
