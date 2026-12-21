"""Synthetic ECG-like recordings with known shifts. Used only to check that the code
works end to end. It says nothing about real ECGs.
The signals go through the same beats_from_signal() as the real data."""
import numpy as np

import config as cfg
from data import beats_from_signal, concat

SYMBOLS = np.array(["N", "A", "V"])


def _beat(kind, width):
    t = (np.arange(cfg.WIN) - cfg.PRE) / cfg.FS

    def g(c, w, a):
        return a * np.exp(-0.5 * ((t - c) / w) ** 2)

    if kind == 0:       # normal: P wave, narrow QRS, T wave
        return g(-0.16, 0.025, 0.15) + g(0, 0.012 * width, 1.0) - g(-0.02, 0.01, 0.12) + g(0.22, 0.05, 0.3)
    if kind == 1:       # SVEB: weak or odd P wave, near-normal QRS
        return g(-0.12, 0.03, 0.05) + g(0, 0.013 * width, 0.95) - g(-0.02, 0.01, 0.1) + g(0.2, 0.05, 0.28)
    return g(0, 0.035 * width, 1.1) - g(0.2, 0.07, 0.4)     # VEB: wide, inverted T


def make_record(rec, n_beats, priors, rr_range, noise, width, rng):
    y = rng.choice(3, n_beats, p=priors)
    rr = rng.uniform(*rr_range) * rng.normal(1, 0.04, n_beats - 1)
    for i in range(1, n_beats - 1):         # ectopic beats come early, then a pause
        if y[i] == 1:
            rr[i - 1] *= 0.75
            rr[i] *= 1.05
        elif y[i] == 2:
            rr[i - 1] *= 0.70
            rr[i] *= 1.30
    idx = cfg.WIN + np.concatenate([[0], np.cumsum(np.round(rr * cfg.FS).astype(int))])
    x = rng.normal(0, noise, idx[-1] + 2 * cfg.WIN)
    jitter = width * rng.uniform(0.9, 1.15)
    for r, kind in zip(idx, y):
        x[r - cfg.PRE:r + cfg.POST] += _beat(kind, jitter)
    d = beats_from_signal(x, idx, SYMBOLS[y])
    d["rec"] = d["patient"] = np.full(len(d["y"]), rec)
    return d


def make_db(n_rec, n_beats, priors, rr_range, noise, width, seed, first_id=0):
    rng = np.random.default_rng(seed)
    parts = []
    for r in range(n_rec):
        mix = rng.dirichlet(np.array(priors) * 60)      # each person has their own class mix
        parts.append(make_record(first_id + r, n_beats, mix, rr_range, noise, width, rng))
    return concat(parts)


def make_study(seed=0, n_beats=600):
    """Training set, in-domain test set, and a shifted external set (class mix,
    heart rate, noise and QRS width all differ)."""
    src = dict(priors=[0.89, 0.04, 0.07], rr_range=(0.7, 1.0), noise=0.10, width=1.0)
    tgt = dict(priors=[0.74, 0.12, 0.14], rr_range=(0.55, 0.8), noise=0.18, width=1.08)
    train = make_db(12, n_beats, seed=seed, **src)
    targets = {"in-domain": make_db(8, n_beats, seed=seed + 1, first_id=100, **src),
               "external": make_db(8, n_beats, seed=seed + 2, first_id=200, **tgt)}
    return train, targets
