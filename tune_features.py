"""Feature selection on DS1 only. DS2 and INCART are never loaded here.

Rule, fixed before running: every combination in config.CANDIDATES, uncorrected
shared-covariance Gaussian model, leave-one-DS1-patient-out, confusion matrices
pooled over patients. The highest pooled macro-F1 wins (best shrinkage per candidate).
Writes results/feature_selection.csv. Then copy the winner into config.FEATURES."""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

import config as cfg
from data import build_dataset, subset
from features import tabular
from metrics import confusion, from_confusion
from models import fit_pca, lda
from report_tables import write_csv

train = build_dataset(cfg.MIT_DIR, cfg.DS1, "mitdb", "ds1")
names = list(cfg.CANDIDATES)
candidates = [dict(zip(names, v)) for v in itertools.product(*cfg.CANDIDATES.values())]
cms = np.zeros((len(candidates), len(cfg.SHRINKAGES), 3, 3), dtype=int)

folds = list(LeaveOneGroupOut().split(train["y"], groups=train["patient"]))
for k, (tr, va) in enumerate(folds):
    d_tr, d_va = subset(train, tr), subset(train, va)
    # One PCA per fold: with the full SVD solver the first n components do not depend
    # on how many are kept, so smaller n_pca values are just the first columns.
    pca = fit_pca(d_tr["wave"], max(cfg.CANDIDATES["n_pca"]))
    z_tr = pca.transform(d_tr["wave"].astype(np.float64))
    z_va = pca.transform(d_va["wave"].astype(np.float64))
    for i, c in enumerate(candidates):
        opts = {key: v for key, v in c.items() if key != "n_pca"}
        a = np.hstack([z_tr[:, :c["n_pca"]], tabular(d_tr, False, **opts)])
        b = np.hstack([z_va[:, :c["n_pca"]], tabular(d_va, False, **opts)])
        sc = StandardScaler().fit(a)
        a, b = sc.transform(a), sc.transform(b)
        for j, s in enumerate(cfg.SHRINKAGES):
            cms[i, j] += confusion(d_va["y"], lda(s).fit(a, d_tr["y"]).predict(b))
    print(f"fold {k + 1}/{len(folds)} done", flush=True)

rows = []
for i, c in enumerate(candidates):
    scores = [from_confusion(cms[i, j]) for j in range(len(cfg.SHRINKAGES))]
    j = int(np.argmax([s["macro_f1"] for s in scores]))
    s = scores[j]
    rows.append([c[n] for n in names] + [cfg.SHRINKAGES[j], round(s["macro_f1"], 4)]
                + [round(f, 4) for f in s["f1"]])
rows.sort(key=lambda r: -r[len(names) + 1])
header = names + ["shrinkage", "macro_f1", "f1_N", "f1_SVEB", "f1_VEB"]
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
write_csv(os.path.join(cfg.RESULTS_DIR, "feature_selection.csv"), header, rows)

print("\nTop 10 on DS1 leave-one-patient-out:")
print(header)
for r in rows[:10]:
    print(r)
print("\nFreeze in config.py: FEATURES =", dict(zip(names, rows[0][:len(names)])))
