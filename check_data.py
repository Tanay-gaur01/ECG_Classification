"""Data audit: record lists, leads, patients and beat counts. Writes results/data_summary.md."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np

import config as cfg
from data import load_splits
from report_tables import md_table, write_text

splits = load_splits()
expected_records = {"DS1": cfg.DS1, "DS2": cfg.DS2, "INCART": cfg.INCART}
rows = []
for name, d in splits.items():
    assert sorted(np.unique(d["rec"]).tolist()) == sorted(expected_records[name]), f"{name}: records missing"
    for key in ["wave", "pre", "post", "loc", "prev_ratio", "corr_prev", "rec_med"]:
        assert np.isfinite(d[key]).all(), f"{name}: non-finite values in {key}"
    assert (d["pre"] > 0).all() and (d["post"] > 0).all(), f"{name}: RR interval not positive"
    n, s, v = np.bincount(d["y"], minlength=3)
    total = len(d["y"])
    rows.append([name, len(np.unique(d["rec"])), len(np.unique(d["patient"])), n, s, v,
                 f"{100 * s / total:.2f}%", f"{100 * v / total:.2f}%", f"{np.median(d['pre']):.3f}"])

shared = set(splits["DS1"]["patient"].tolist()) & set(splits["DS2"]["patient"].tolist())
inc = splits["INCART"]
sveb = {int(p): int(((inc["patient"] == p) & (inc["y"] == 1)).sum()) for p in np.unique(inc["patient"])}
top = sorted(sveb.items(), key=lambda kv: -kv[1])[:3]
total_s = sum(sveb.values())

text = "# Data summary\n\n" + md_table(
    ["split", "records", "patients", "N", "SVEB", "VEB", "SVEB share", "VEB share", "median pre-RR (s)"], rows)
text += f"\nSubjects in both DS1 and DS2: {sorted(shared)} (records 201 and 202 are one person).\n"
text += "\nINCART patients with the most SVEB beats: " + ", ".join(
    f"patient {p}: {c} ({100 * c / total_s:.0f}%)" for p, c in top) + ".\n"
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
write_text(os.path.join(cfg.RESULTS_DIR, "data_summary.md"), text)
print(text)
