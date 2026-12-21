"""Main study: train on MIT-BIH DS1, evaluate on DS2 (in-domain) and INCART (external).
Writes results/main_results.{json,md} and results/posteriors.npz (used by run_analysis.py)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np

import config as cfg
from data import load_splits
from experiments import GRID, EXTRA_GRID, fit_posteriors, predict, evaluate
from report_tables import MODEL_NAMES, ci_text, md_table, write_text

TARGETS = ["DS2", "INCART"]


def save_posteriors(fits, path):
    arrays = {}
    for (kind, rr_norm, seed), f in fits.items():
        key = f"{kind}__{int(rr_norm)}__{seed}"
        arrays[f"{key}__train_prior"] = f["train_prior"]
        for t, p in f["post"].items():
            arrays[f"{key}__{t}"] = p
    np.savez_compressed(path, **arrays)


def results_table(res, grid):
    rows = []
    for kind in MODEL_NAMES:
        for t in TARGETS:
            for name, *_ in grid:
                r = res[f"{kind}|{name}|{t}"]
                diff = r.get("vs_uncorrected")
                change = (f"{diff['sveb_f1']['diff']:+.3f} ({diff['sveb_f1']['ci'][0]:+.3f} to "
                          f"{diff['sveb_f1']['ci'][1]:+.3f})") if diff else "-"
                rows.append([MODEL_NAMES[kind], t, name, f"{r['prec'][1]:.3f}", f"{r['rec'][1]:.3f}",
                             ci_text(r["f1"][1], r["ci"]["sveb_f1"]), change,
                             ci_text(r["macro_f1"], r["ci"]["macro_f1"])])
    return md_table(["model", "target", "setting", "SVEB precision", "SVEB recall",
                     "SVEB F1 (95% CI)", "change in SVEB F1 (paired 95% CI)", "macro-F1 (95% CI)"], rows)


def confusion_tables(res):
    text = ""
    for key, r in res.items():
        kind, name, t = key.split("|")
        rows = [[f"true {c}", *r["cm"][i]] for i, c in enumerate(cfg.CLASSES)]
        text += f"\n**{MODEL_NAMES[kind]}, {name}, {t}**\n\n"
        text += md_table([""] + [f"pred {c}" for c in cfg.CLASSES], rows)
    return text


def main():
    if cfg.FEATURES is None:
        sys.exit("config.FEATURES is not frozen yet. Run tune_features.py first.")
    splits = load_splits()
    train = splits.pop("DS1")
    fits = fit_posteriors(train, splits, cfg.FEATURES)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    save_posteriors(fits, os.path.join(cfg.RESULTS_DIR, "posteriors.npz"))

    # Predictions are all made before any target label is used.
    preds = predict(fits, splits, GRID + EXTRA_GRID)
    res = evaluate(preds, splits)

    meta = dict(features=cfg.FEATURES, miss_cost=cfg.MISS_COST, n_boot=cfg.N_BOOT,
                mlp_ensemble_seeds=cfg.MLP_ENSEMBLE_SEEDS,
                shrinkage={f"rr_norm={r}": fits[("gda", r, 0)]["shrinkage"] for r in (False, True)},
                train_prior=fits[("gda", False, 0)]["train_prior"].tolist())
    with open(os.path.join(cfg.RESULTS_DIR, "main_results.json"), "w") as f:
        json.dump(dict(meta=meta, results=res), f, indent=1)

    text = "# Main results\n\n"
    text += f"Features: `{cfg.FEATURES}`. Miss cost {cfg.MISS_COST:g}. "
    text += f"CIs: {cfg.N_BOOT} bootstrap resamples of whole records. "
    text += "Changes are measured against the uncorrected setting of the same model.\n\n"
    text += "## Main grid\n\n" + results_table(res, GRID)
    text += "\n## Supplementary rows (added to complete the design; not part of the main grid)\n\n"
    text += results_table(res, EXTRA_GRID)
    text += "\n## Confusion matrices\n" + confusion_tables(res)
    write_text(os.path.join(cfg.RESULTS_DIR, "main_results.md"), text)
    print(text.split("## Confusion")[0])


if __name__ == "__main__":
    main()
