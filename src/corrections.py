"""Class-prior re-estimation and the cost-sensitive Bayes decision rule."""
import numpy as np

import config as cfg


def adjust_prior(post, train_prior, new_prior):
    """Bayes rule with a different prior: p'(y|x) is proportional to p(y|x) p'(y) / p(y)."""
    adj = post * (new_prior / train_prior)
    return adj / adj.sum(axis=1, keepdims=True)


def em_prior(post, train_prior, max_iter=cfg.EM_MAX_ITER, tol=cfg.EM_TOL):
    """Saerens, Latinne and Decaestecker (2002). Estimates the target priors from
    unlabeled posteriors, assuming only p(y) differs between the databases.
    Returns (adjusted posteriors, estimated priors, info)."""
    prior = np.asarray(train_prior, dtype=float)
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        new = adjust_prior(post, train_prior, prior).mean(axis=0)
        converged = np.abs(new - prior).max() < tol
        prior = new
        if converged:
            break
    return adjust_prior(post, train_prior, prior), prior, dict(iterations=it, converged=bool(converged))


def cost_matrix(miss=cfg.MISS_COST):
    """C[predicted, true] with classes 0=N, 1=SVEB, 2=VEB."""
    C = np.ones((3, 3)) - np.eye(3)
    C[0, 1] = C[0, 2] = miss        # an ectopic beat called normal
    return C


def decide(post, use_cost, miss=cfg.MISS_COST):
    """Largest posterior, or smallest expected cost."""
    if not use_cost:
        return post.argmax(axis=1)
    risk = post @ cost_matrix(miss).T       # risk[n, pred] = sum_true P(true|x) C[pred, true]
    return risk.argmin(axis=1)
