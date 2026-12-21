"""Metrics and cluster-bootstrap intervals, all computed from confusion matrices."""
import numpy as np

import config as cfg

BOOT_NAMES = ["sveb_prec", "sveb_rec", "sveb_f1", "macro_f1"]


def confusion(y, p):
    """3x3 counts, rows = true class, columns = predicted class."""
    return np.bincount(3 * y + p, minlength=9).reshape(3, 3)


def _div(a, b):
    return np.divide(a, b, out=np.zeros(np.shape(a)), where=b > 0)


def _prf(cm):
    """Works on one matrix or on a stack of them (..., 3, 3)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    n_pred, n_true = cm.sum(axis=-2), cm.sum(axis=-1)
    return _div(tp, n_pred), _div(tp, n_true), _div(2 * tp, n_pred + n_true)


def from_confusion(cm):
    prec, rec, f1 = _prf(cm)
    return dict(prec=prec.tolist(), rec=rec.tolist(), f1=f1.tolist(),
                macro_f1=float(f1.mean()), acc=float(np.trace(cm) / max(cm.sum(), 1)),
                cm=cm.tolist())


def summarize(y, p):
    return from_confusion(confusion(y, p))


def group_confusions(y, p, groups):
    """One confusion matrix per record (or per patient)."""
    ids, g = np.unique(groups, return_inverse=True)
    counts = np.bincount(9 * g + 3 * y + p, minlength=9 * len(ids))
    return ids, counts.reshape(len(ids), 3, 3)


def bootstrap_weights(n_groups, n_boot=cfg.N_BOOT, seed=cfg.BOOT_SEED):
    """How many times each group is drawn in each resample (with replacement)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=n_boot)


def _boot_values(cms, weights):
    total = np.tensordot(weights, cms, axes=1)          # (n_boot, 3, 3)
    prec, rec, f1 = _prf(total)
    return np.stack([prec[:, 1], rec[:, 1], f1[:, 1], f1.mean(axis=1)], axis=1)


def _interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5], axis=0)
    return {n: [float(a), float(b)] for n, a, b in zip(BOOT_NAMES, lo, hi)}


def bootstrap_ci(y, p, groups, **kw):
    """95% CI from resampling whole groups, because beats within one are not independent."""
    _, cms = group_confusions(y, p, groups)
    return _interval(_boot_values(cms, bootstrap_weights(len(cms), **kw)))


def paired_difference(y, p_new, p_base, groups, **kw):
    """Change from p_base to p_new with a 95% CI. Both use the same resamples."""
    _, a = group_confusions(y, p_new, groups)
    _, b = group_confusions(y, p_base, groups)
    w = bootstrap_weights(len(a), **kw)
    ci = _interval(_boot_values(a, w) - _boot_values(b, w))
    one = np.ones((1, len(a)))
    point = (_boot_values(a, one) - _boot_values(b, one))[0]
    return {n: dict(diff=float(v), ci=ci[n]) for n, v in zip(BOOT_NAMES, point)}
