"""Sanity run on synthetic shift data (no downloads). Not evidence about real ECGs."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config as cfg
from experiments import GRID, fit_posteriors, predict, evaluate
from synthetic import make_study

FEATURES = dict(n_pca=8, log_rr=True, ratios=True, shape=True, ctx=True)

train, targets = make_study()
fits = fit_posteriors(train, targets, FEATURES, mlp_seeds=cfg.MLP_ENSEMBLE_SEEDS[:2], log=lambda *_: None)
res = evaluate(predict(fits, targets, GRID), targets)

os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
with open(os.path.join(cfg.RESULTS_DIR, "synthetic_results.json"), "w") as f:
    json.dump(res, f, indent=1)
for key, r in res.items():
    line = f"{key:36s} SVEB P/R/F1 = {r['prec'][1]:.3f}/{r['rec'][1]:.3f}/{r['f1'][1]:.3f}"
    if "est_prior" in r:
        line += f"  SVEB prior true {r['true_prior'][1]:.3f}, estimated {r['est_prior'][1]:.3f}"
    print(line)
