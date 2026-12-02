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
(per block and block-averaged) and ``dev`` scored with bootstrap intervals by object,
raw and under each clip granularity (``_clip_global``, ``_clip_band_horizon``).
``all`` is every train window. Each run is recorded under ``<out>/n<size>_seed<k>/``.
``--scaling`` defaults to ``asinh`` (``dataset.DEFAULT_SCALING``). ``--rescore`` trains
nothing and scores the saved predictions.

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
    p.add_argument("--scaling", default=D.DEFAULT_SCALING, choices=list(D.TARGET_SCALINGS))
    p.add_argument("--sizes", nargs="+", default=["5000", "10000", "25000", "all"])
    p.add_argument("--rescore", action="store_true",
                   help="don't train: score the runs already in --out from their predictions")
    a = p.parse_args()

    cfg = TM.config_from(a)
    data = D.load_residual_run(a.run, misfit=a.misfit)
    train_all = data.only("train")
    sizes = parse_sizes(a.sizes, train_all.n_windows)
    software = E.software_record()
    subsets = {seed: D.nested_window_subsets(train_all, sizes, seed) for seed in a.seeds}
    name = {(n, seed): f"n{n}_seed{seed}" for n in sizes for seed in a.seeds}
    if not a.rescore:
        for n in sizes:
            for seed in a.seeds:
                TM.train_one(data, train_all.select(subsets[seed][n]), a.scaling, seed, cfg,
                             a.out, device=a.device, n_boot=a.n_boot, boot_seed=a.boot_seed,
                             software=software, name=name[n, seed],
                             extra={"learning_curve": {"size": n, "subset_seed": seed,
                                                       "sizes": sizes}})
    stops = []
    for n in sizes:
        for seed in a.seeds:
            t = json.loads((a.out / name[n, seed] / "record.json").read_text())["training"]
            stops.append({"size": n, "seed": seed, "fit_windows": t["fit_windows"],
                          "val_windows": t["val_windows"], "stop_step": t["stop_step"],
                          "best_step": t["best_step"], "best_val_loss": t["best_val_loss"],
                          "hit_step_cap": t["hit_step_cap"]})

    # every size scored from the saved predictions, raw and under each clip fitted on its
    # fitting part; paired ratios between consecutive sizes on the same bootstrap draws
    rows, ratios, preds = [], [], {}
    for n in sizes:
        runs = []
        for seed in a.seeds:
            train = train_all.select(subsets[seed][n])
            got = TM.load_predictions(a.out, name[n, seed])
            clips = TM.fit_clips(TM.recorded_fit_part(train, a.out, name[n, seed]))
            runs.append({s: TM.clip_variants(data.only(s), got[s], clips) for s in TB.SETS})
        for variant in TM.VARIANTS:
            preds[f"{n}{variant}"] = {s: [r[s][variant] for r in runs] for s in TB.SETS}
            for s in TB.SETS:
                rows += E.evaluate(E.EvalSet.from_data(data, s), preds[f"{n}{variant}"][s],
                                   model=f"n{n}{variant}", n_boot=a.n_boot, seed=a.boot_seed)
    for s in TB.SETS:
        es = E.EvalSet.from_data(data, s)
        for small, big in zip(sizes[:-1], sizes[1:], strict=True):
            for variant in TM.VARIANTS:
                for r in E.compare(es, preds[f"{small}{variant}"][s], preds[f"{big}{variant}"][s],
                                   n_boot=a.n_boot, seed=a.boot_seed):
                    ratios.append({**r, "a_size": small, "b_size": big,
                                   "variant": variant.strip("_") or "raw"})
    (a.out / "summary.json").write_text(json.dumps({"rows": rows, "ratios": ratios,
                                                    "sizes": sizes, "stopping": stops}))
    (a.out / "scored_with.json").write_text(json.dumps(software, indent=1))

    cfg_rec = TM.recorded_config(a.out, name[sizes[0], a.seeds[0]])  # as trained
    models = [f"n{n}" for n in sizes]
    lines = [f"# Learning curve, plain MLP ({a.scaling}), on {data.info.run_id}", ""]
    lines += [f"- {c}" for c in TB.CAVEATS] + [
        f"- Sizes (train windows) {sizes}, nested per seed; seeds {a.seeds}; config "
        f"{cfg_rec}; same recipe and step cap at every size (each size includes its "
        f"{cfg_rec['val_fraction']:.0%} early-stopping objects); misfit mode {a.misfit}.",
        "- `_clip_global`: predictions clipped per component to the run's fitting-part target "
        "range; `_clip_band_horizon`: to its range per altitude band, horizon and component. "
        "No suffix: the network's own output.", ""]
    lines += ["### Early stopping per run", "",
              "| size | seed | fit windows | validation windows | stop step | best step | "
              "best validation loss | hit the step cap |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['size']} | {r['seed']} | {r['fit_windows']} | {r['val_windows']} | "
              f"{r['stop_step']} | {r['best_step']} | {r['best_val_loss']:.4g} | "
              f"{r['hit_step_cap']} |" for r in stops] + [""]
    for s, scope in (("dev_time", "block_mean"), ("dev", "all")):
        for stat in ("median_norm", "p95_norm", "share_worse", "max_norm"):
            for variant in TM.VARIANTS:
                lines += [f"### {s} ({scope}), by altitude band ({stat}{variant}, km)", "",
                          E.markdown_table(rows, models=[m + variant for m in models],
                                           set_name=s, scope=scope, kind="altitude_band",
                                           statistic=stat), ""]
        lines += [f"### {s} ({scope}), all windows (median_norm, km)", "",
                  E.markdown_table(rows, models=models, set_name=s, scope=scope, kind="all"), ""]
    lines += ["### Paired ratio of median norm, larger size over the next smaller one", "",
              "Below 1: error still falls. Interval from the same object resamples for both.",
              "", "| set | variant | sizes | stratum | horizon | smaller | larger | ratio [95%] |",
              "|---|---|---|---|---|---|---|---|"]
    for r in ratios:
        lines.append(f"| {r['set']} | {r['variant']} | {r['a_size']} -> {r['b_size']} | "
                     f"{r['stratum']} | {r['horizon']} | {E._fmt(r['a'])} | {E._fmt(r['b'])} | "
                     f"{r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] |")
    (a.out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
