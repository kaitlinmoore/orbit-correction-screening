"""Fit and score the non-network baselines on the development sets.

    uv run python scripts/train_baselines.py \\
        --run data/derived/residuals/first_batch_v5 \\
        --out data/derived/models/baselines

Baselines (``orbit_correction.baselines``): zero correction (uncorrected SGP4); SGP4
plus a constant along-track drift rate fitted on train, one rate per altitude band x
solar bin x eccentricity bin, the median of per-window least-squares rates (the
reported form, ``drift_band_solar_ecc_median``); SGP4 with B* = 0 as the truth estimate
(``sgp4_bstar0``, no fitting, no truth); and, kept for comparison, a constant
along-track acceleration (``T = a dt^2``, median of per-window fits, a labelled extra),
the pooled least-squares rate per band x solar x eccentricity bin and one least-squares
rate per band. Each is scored on ``dev`` and on ``dev_time`` (per time block and
block-averaged) with bootstrap intervals resampled by object
(``orbit_correction.evaluation``), on the same draws for every model.

Reads train, dev and dev_time rows only, through ``dataset.load_residual_run``, which
refuses any other label and any run not pinned to the current split and residual
configs. Writes one directory per baseline (``record.json``, ``predictions.npz``) and
``report.md`` / ``summary.json`` in ``--out``. Errors are curvilinear RTN, not
Cartesian miss distances.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from orbit_correction import baselines as B
from orbit_correction import dataset as D
from orbit_correction import evaluation as E

SETS = ("dev", "dev_time")


def baseline_models(train: D.ResidualData) -> dict[str, object]:
    """The non-network baselines, fitted on ``train`` where they need fitting."""
    return {
        "zero": B.ZeroCorrection(),
        "drift_band_solar_ecc_median": B.ConstantAlongTrackDrift(
            "band_solar_ecc", fit_rule="median").fit(train),
        "sgp4_bstar0": B.Sgp4ZeroBstar(),
        "accel_band_solar_ecc_median": B.ConstantAlongTrackDrift(
            "band_solar_ecc", fit_rule="median", shape="quadratic").fit(train),
        "drift_band_solar_ecc": B.ConstantAlongTrackDrift(
            "band_solar_ecc", fit_rule="lstsq").fit(train),
        "drift_band": B.ConstantAlongTrackDrift("band", fit_rule="lstsq").fit(train),
    }


#: The baselines in the headline tables: the pooled least-squares drift rates are
#: worse than SGP4 everywhere on ``first_batch_v5`` and appear in the full tables only.
HEADLINE_BASELINES = ("zero", "drift_band_solar_ecc_median", "sgp4_bstar0",
                      "accel_band_solar_ecc_median")


def score(data: D.ResidualData, model, name: str, *, n_boot: int, boot_seed: int
          ) -> tuple[list[dict], dict]:
    """Rows of every statistic on dev and dev_time, and the predictions per set."""
    rows, preds = [], {}
    for s in SETS:
        es = E.EvalSet.from_data(data, s)
        preds[s] = data.only(s).predict(model)
        rows += E.evaluate(es, [preds[s]], model=name, n_boot=n_boot, seed=boot_seed)
    return rows, preds


def report_sections(rows: list[dict], models: list[str]) -> list[str]:
    """The standard tables: dev_time block mean and per block, then dev, median norm."""
    out = []
    for kind in E.STRATA:
        out += [f"### dev_time, block-averaged, by {kind} (median curvilinear norm, km)", "",
                E.markdown_table(rows, models=models, set_name="dev_time", scope="block_mean",
                                 kind=kind), ""]
    blocks = sorted({r["scope"] for r in rows if r["scope"].startswith("block:")})
    for b in blocks:
        out += [f"### dev_time, {b}, all windows (median curvilinear norm, km)", "",
                E.markdown_table(rows, models=models, set_name="dev_time", scope=b,
                                 kind="all"), ""]
    for kind in ("all", "altitude_band"):
        out += [f"### dev, by {kind} (median curvilinear norm, km)", "",
                E.markdown_table(rows, models=models, set_name="dev", scope="all", kind=kind),
                ""]
    for stat, what in (("p95_norm", "95th percentile of the norm, km"),
                       ("max_norm", "largest norm, km"),
                       ("share_worse", "share of windows the correction makes worse than SGP4")):
        for s in ("dev_time", "dev"):
            scope = "block_mean" if s == "dev_time" else "all"
            out += [f"### {s} ({scope}), by altitude band ({what})", "",
                    E.markdown_table(rows, models=models, set_name=s, scope=scope,
                                     kind="altitude_band", statistic=stat), ""]
    for stat in ("median_abs_r", "median_abs_t", "median_abs_n"):
        out += [f"### dev_time, block-averaged, by altitude band ({stat}, km)", "",
                E.markdown_table(rows, models=models, set_name="dev_time", scope="block_mean",
                                 kind="altitude_band", statistic=stat), ""]
    return out


def ratio_section(data: D.ResidualData, preds: dict[str, dict[str, list]],
                  pairs: list[tuple[str, str]], *, n_boot: int, boot_seed: int) -> list[str]:
    """Paired ratios of median norm (B over A) on the same object resamples, by band.

    ``preds[model][set]`` is a list of (W, H, 3) predictions, one per seed (seed means
    are compared).
    """
    out = ["### Paired ratio of median norm, model B over model A (below 1: B better)", "",
           "| set | A | B | stratum | horizon | A | B | ratio [95%] |",
           "|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        es = E.EvalSet.from_data(data, s)
        for ma, mb in pairs:
            for r in E.compare(es, preds[ma][s], preds[mb][s], n_boot=n_boot,
                               seed=boot_seed):
                out.append(f"| {s} | {ma} | {mb} | {r['stratum']} | {r['horizon']} | "
                           f"{E._fmt(r['a'])} | {E._fmt(r['b'])} | {r['ratio']:.3f} "
                           f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] |")
    return out + [""]


CAVEATS = [
    "Errors are curvilinear RTN (T and N are arcs at the SGP4 radius), cheap-minus-truth "
    "residual minus the prediction: not Cartesian miss distances, which come with screening.",
    "Cells: value (mean over seeds) ± spread over seeds (sample sd, when there are several) "
    "[95% bootstrap interval of the seed mean, objects resampled with replacement].",
    "dev_time block means average the blocks that hold the stratum (n blocks beside the "
    "window count when fewer than four).",
    "share_worse: share of windows whose corrected norm exceeds SGP4's own; max_norm: the "
    "largest corrected norm (its interval is that of a maximum, read loosely).",
    "dev_time is the development stand-in for the test condition; it is expected to read a "
    "little better than test error (methodology, Splits). dev shares every date with training.",
    "No test-role or held-out row is read.",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--misfit", choices=D.MISFIT_MODES, default="keep")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--boot-seed", type=int, default=0)
    a = p.parse_args()

    data = D.load_residual_run(a.run, misfit=a.misfit)
    train = data.only("train")
    software = E.software_record()
    models = baseline_models(train)
    all_rows, all_preds = [], {}
    for name, model in models.items():
        rows, preds = score(data, model, name, n_boot=a.n_boot, boot_seed=a.boot_seed)
        all_rows += rows
        all_preds[name] = {s: [preds[s]] for s in SETS}
        E.write_run(a.out / name, {
            "experiment": a.out.name, "run": name, "model": name,
            "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "config": {"misfit": a.misfit, "n_boot": a.n_boot, "boot_seed": a.boot_seed},
            "seed": None, "data": data.info.record(), "software": software,
            "fitted": model.state() if hasattr(model, "state") else {},
            "train_windows": train.n_windows, "metrics": rows,
        }, preds)
        print(f"{name}: scored", flush=True)
    names = list(models)
    (a.out / "summary.json").write_text(json.dumps(all_rows))
    lines = [f"# Baselines on {data.info.run_id} (development sets)", ""]
    lines += [f"- {c}" for c in CAVEATS] + [
        f"- Windows: train {train.n_windows}, dev {data.only('dev').n_windows}, dev_time "
        f"{data.only('dev_time').n_windows}; misfit mode {a.misfit}.", ""]
    lines += report_sections(all_rows, names)
    lines += ratio_section(data, all_preds, [("zero", "sgp4_bstar0"),
                                             ("sgp4_bstar0", "drift_band_solar_ecc_median")],
                           n_boot=a.n_boot, boot_seed=a.boot_seed)
    (a.out / "report.md").write_text("\n".join(lines))
    print(f"wrote {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
