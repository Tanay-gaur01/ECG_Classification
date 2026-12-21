"""Feature groups. None of them reads labels.

rec_med (the record's median RR) is used in one place only: the absolute RR
features when rr_norm=True. So the uncorrected model has no trace of the correction.
The ratio and context features are ratios of intervals, so rescaling a recording's
RR values does not change them."""
import numpy as np

import config as cfg


def rr_absolute(d, rr_norm, log_rr):
    """pre, post and local mean RR. With rr_norm they are divided by the record median."""
    f = np.stack([d["pre"], d["post"], d["loc"]], axis=1)
    if rr_norm:
        f = f / d["rec_med"][:, None]
    return np.log(np.clip(f, 1e-3, None)) if log_rr else f


def rr_ratios(d, log_rr):
    """How early the beat is, the pause after it, and the two compared."""
    f = np.stack([d["pre"] / d["loc"], d["post"] / d["loc"], d["pre"] / d["post"]], axis=1)
    return np.log(np.clip(f, 1e-3, None)) if log_rr else f


def _width(a, level):
    """Seconds around the main peak where |signal| stays above level * peak."""
    peak = a.argmax(axis=1)
    above = a >= level * a[np.arange(len(a)), peak][:, None]
    cols = np.arange(a.shape[1])
    # last sample below the level before the peak, first one after it
    left = np.where(~above & (cols < peak[:, None]), cols, -1).max(axis=1)
    right = np.where(~above & (cols > peak[:, None]), cols, a.shape[1]).min(axis=1)
    return (right - left - 1) / cfg.FS


def shape_features(wave):
    """QRS width and amplitude measures from 0.12 s either side of the R peak."""
    half = int(0.12 * cfg.FS)
    qrs = wave[:, cfg.PRE - half:cfg.PRE + half].astype(np.float64)
    a = np.abs(qrs)
    return np.stack([_width(a, 0.5), _width(a, 0.25), qrs.max(axis=1), qrs.min(axis=1),
                     a.mean(axis=1)], axis=1)


def context_features(d, log_rr):
    """Uses only earlier beats: was the previous beat early, and does this beat
    look like the recent ones?"""
    prev = d["prev_ratio"]
    if log_rr:
        prev = np.log(np.clip(prev, 1e-3, None))
    return np.stack([prev, d["corr_prev"]], axis=1)


def tabular(d, rr_norm, log_rr=False, ratios=False, shape=False, ctx=False, rr_abs=True):
    """Every feature except the PCA of the waveform. rr_abs=False is used by the ablation."""
    blocks = []
    if rr_abs:
        blocks.append(rr_absolute(d, rr_norm, log_rr))
    if ratios:
        blocks.append(rr_ratios(d, log_rr))
    if shape:
        blocks.append(shape_features(d["wave"]))
    if ctx:
        blocks.append(context_features(d, log_rr))
    return np.hstack(blocks) if blocks else np.empty((len(d["pre"]), 0))
