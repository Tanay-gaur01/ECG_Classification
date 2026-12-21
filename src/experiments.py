"""The controlled comparison. It is split in two steps on purpose:
predict() never sees target labels, and evaluate() is the only place they are used."""
import numpy as np

import config as cfg
from corrections import em_prior, decide
from data import without_labels
from metrics import summarize, bootstrap_ci, paired_difference
from models import Pipeline

GRID = [  # name, rr_norm, prior, cost
    ("uncorrected", False, False, False),
    ("prior only", False, True, False),
    ("RR norm only", True, False, False),
    ("prior + RR norm", True, True, False),
    ("cost rule only", False, False, True),
    ("prior + RR + cost", True, True, True),
]
# Not in the main grid. Added to complete the 2x2x2 design; reported separately.
EXTRA_GRID = [
    ("prior + cost", False, True, True),
    ("RR + cost", True, False, True),
]


def fit_posteriors(train, targets, features, kinds=("gda", "mlp"), mlp_seeds=None, log=print):
    """One fit per (model, RR setting, seed). Returns
    {(kind, rr_norm, seed): {"train_prior", "shrinkage", "post": {target: array}}}."""
    mlp_seeds = cfg.MLP_REPORT_SEEDS if mlp_seeds is None else mlp_seeds
    unlabeled = {t: without_labels(d) for t, d in targets.items()}
    out = {}
    for kind in kinds:
        for rr_norm in (False, True):
            shrinkage = None
            for seed in ([0] if kind == "gda" else mlp_seeds):
                m = Pipeline(features, kind, seed=seed, shrinkage=shrinkage).fit(train, rr_norm)
                out[(kind, rr_norm, seed)] = dict(
                    train_prior=m.train_prior,
                    shrinkage=m.shrinkage if kind == "gda" else None,
                    post={t: m.posterior(d) for t, d in unlabeled.items()})
                log(f"fitted {kind} rr_norm={rr_norm} seed={seed}"
                    + (f" shrinkage={m.shrinkage}" if kind == "gda" else ""))
    return out


def apply_setting(fits, kind, seeds, target, rr_norm, use_prior, use_cost, miss=cfg.MISS_COST):
    """Prior correction is applied to each seed's posteriors, which are then averaged.
    Returns (predicted classes, mean estimated prior or None, EM info per seed)."""
    posts, priors, infos = [], [], []
    for seed in seeds:
        f = fits[(kind, rr_norm, seed)]
        p = f["post"][target]               # all beats of the target, labels unused
        if use_prior:
            p, prior, info = em_prior(p, f["train_prior"])
            priors.append(prior)
            infos.append(info)
        posts.append(p)
    pred = decide(np.mean(posts, axis=0), use_cost, miss)
    return pred, (np.mean(priors, axis=0) if priors else None), infos


def headline_seeds(kind, fits):
    if kind == "gda":
        return [0]
    return [s for s in cfg.MLP_ENSEMBLE_SEEDS if (kind, False, s) in fits]


def predict(fits, targets, grid=GRID):
    """{(kind, setting, target): (pred, est_prior, em_info)}. Needs no labels."""
    kinds = sorted({k for k, _, _ in fits})
    return {(kind, name, t): apply_setting(fits, kind, headline_seeds(kind, fits), t,
                                           rr_norm, prior, cost)
            for kind in kinds for name, rr_norm, prior, cost in grid for t in targets}


def evaluate(preds, targets, base="uncorrected"):
    """Scores the predictions. Differences are measured against the uncorrected model."""
    res = {}
    for (kind, name, t), (pred, est_prior, em_info) in preds.items():
        d = targets[t]
        y = d["y"]
        r = summarize(y, pred)
        r["ci"] = bootstrap_ci(y, pred, d["rec"])
        r["ci_by_patient"] = bootstrap_ci(y, pred, d["patient"])
        r["true_prior"] = (np.bincount(y, minlength=3) / len(y)).tolist()
        if est_prior is not None:
            r["est_prior"] = est_prior.tolist()
            r["em"] = em_info
        if name != base:
            base_pred = preds[(kind, base, t)][0]
            r["vs_uncorrected"] = paired_difference(y, pred, base_pred, d["rec"])
            r["vs_uncorrected_by_patient"] = paired_difference(y, pred, base_pred, d["patient"])
        res[f"{kind}|{name}|{t}"] = r
    return res
