"""Reading PhysioNet records and turning them into beat-level arrays."""
import os
import re
from math import gcd

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

import config as cfg

KEYS = ["wave", "y", "pre", "post", "loc", "prev_ratio", "corr_prev", "rec_med", "rec", "patient"]


def lead_index(sig_names, db):
    """MLII for MIT-BIH, lead II for INCART. No silent fallback to another lead."""
    wanted = "MLII" if db == "mitdb" else "II"
    if wanted not in sig_names:
        raise ValueError(f"lead {wanted} not found in {sig_names}")
    return sig_names.index(wanted)


def preprocess(x, fs):
    """Band-pass filter, then resample to the common rate."""
    sos = butter(3, cfg.BAND, btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, np.nan_to_num(x.astype(np.float64)))
    if fs != cfg.FS:
        g = gcd(cfg.FS, fs)
        x = resample_poly(x, cfg.FS // g, fs // g)
    return x


def _cut(x, r):
    """One beat window around sample r, median removed and scaled to unit SD."""
    if r - cfg.PRE < 0 or r + cfg.POST > len(x):
        return None
    seg = x[r - cfg.PRE:r + cfg.POST]
    seg = seg - np.median(seg)
    sd = seg.std()
    return seg / sd if sd > 1e-8 else None


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def beats_from_signal(x, idx, sym):
    """x: preprocessed signal at FS; idx: R-peak samples; sym: beat symbols.
    Features are computed from every beat mark, so they never depend on the labels.
    Only afterwards are the F and Q beats left out."""
    rr = np.diff(idx) / cfg.FS                  # rr[i] is the interval from beat i to beat i+1
    rec_med = float(np.median(rr))              # uses the whole recording (offline)
    n = len(idx)
    loc = np.full(n, np.nan)
    for i in range(1, n):
        loc[i] = rr[max(0, i - cfg.LOCAL_RR_BEATS):i].mean()

    waves = [_cut(x, r) for r in idx]
    rows = {k: [] for k in KEYS[:-2]}
    past = []                                   # windows of earlier beats only
    for i in range(n):
        w = waves[i]
        usable = w is not None and 1 <= i < n - 1 and sym[i] in cfg.AAMI
        if usable:
            template = np.mean(past[-cfg.CONTEXT_BEATS:], axis=0) if past else w
            # how early the previous beat was (1.0 when there is no earlier interval)
            prev_ratio = rr[i - 2] / loc[i - 1] if i >= 2 else 1.0
            for key, value in [("wave", w), ("y", cfg.AAMI[sym[i]]), ("pre", rr[i - 1]),
                               ("post", rr[i]), ("loc", loc[i]), ("prev_ratio", prev_ratio),
                               ("corr_prev", _corr(w, template)), ("rec_med", rec_med)]:
                rows[key].append(value)
        if w is not None:
            past.append(w)
    out = {k: np.array(v) for k, v in rows.items()}
    out["wave"] = out["wave"].astype(np.float32).reshape(-1, cfg.WIN)
    out["y"] = out["y"].astype(int)
    return out


def patient_id(header, name, db):
    """INCART headers say 'patient N'. In MIT-BIH only 201/202 share a subject."""
    if db == "mitdb":
        return cfg.SAME_SUBJECT.get(int(name), int(name))
    for line in header.comments:
        m = re.search(r"patient\s+(\d+)", line)
        if m:
            return int(m.group(1))
    raise ValueError(f"no patient number in header of {name}")


def record_name(n, db):
    return str(n) if db == "mitdb" else f"I{n:02d}"


def load_record(path, n, db):
    import wfdb
    name = record_name(n, db)
    rec = wfdb.rdrecord(os.path.join(path, name))
    ann = wfdb.rdann(os.path.join(path, name), "atr")
    x = preprocess(rec.p_signal[:, lead_index(rec.sig_name, db)], int(rec.fs))
    idx = np.round(np.asarray(ann.sample) * cfg.FS / rec.fs).astype(int)
    sym = np.asarray(ann.symbol)
    keep = np.isin(sym, list(cfg.BEAT_SYMBOLS))
    out = beats_from_signal(x, idx[keep], sym[keep])
    m = len(out["y"])
    out["rec"] = np.full(m, n)
    out["patient"] = np.full(m, patient_id(rec, name, db))
    return out


def concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in KEYS}


def subset(d, mask):
    return {k: v[mask] for k, v in d.items()}


def without_labels(d):
    """The only form in which target data is given to the models."""
    return {k: v for k, v in d.items() if k != "y"}


def build_dataset(path, records, db, tag):
    """All records of one split, cached as .npz. A missing record is an error."""
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    cache = os.path.join(cfg.CACHE_DIR, f"{tag}_{cfg.CACHE_VERSION}.npz")
    if os.path.exists(cache):
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    out = concat([load_record(path, n, db) for n in records])
    np.savez_compressed(cache, **out)
    return out


def load_splits():
    return {"DS1": build_dataset(cfg.MIT_DIR, cfg.DS1, "mitdb", "ds1"),
            "DS2": build_dataset(cfg.MIT_DIR, cfg.DS2, "mitdb", "ds2"),
            "INCART": build_dataset(cfg.INCART_DIR, cfg.INCART, "incartdb", "incart")}
