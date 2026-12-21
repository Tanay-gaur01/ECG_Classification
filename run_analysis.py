"""Supplementary analyses that help explain the main result. Run after run_real.py.
Nothing here changes the headline settings. Several parts use target labels to
diagnose what happened; they are marked "uses target labels".
Writes results/analysis.json, results/analysis.md and results/incart_per_record.csv."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np

import config as cfg
from corrections import adjust_prior, decide
from data import load_splits, without_labels
from experiments import GRID, apply_setting, headline_seeds
from features import rr_absolute, rr_ratios, shape_features, context_features
from metrics import summarize, bootstrap_ci, paired_difference
from models import Pipeline
from report_tables import MODEL_NAMES, ci_text, md_table, write_csv, write_text

TARGETS = ["DS2", "INCART"]
SETTINGS = {name: (rr, prior, cost) for name, rr, prior, cost in GRID}


def load_posteriors(path):
    fits = {}
    with np.load(path) as z:
        for key in z.files:
            kind, rr, seed, what = key.split("__")
            f = fits.setdefault((kind, bool(int(rr)), int(seed)), dict(post={}))
            if what == "train_prior":
                f["train_prior"] = z[key]
            else:
                f["post"][what] = z[key]
    return fits


def predictions(fits, kind, target, name, miss=cfg.MISS_COST, seeds=None):
    rr_norm, prior, cost = SETTINGS[name]
    seeds = headline_seeds(kind, fits) if seeds is None else seeds
    return apply_setting(fits, kind, seeds, target, rr_norm, prior, cost, miss)


def sveb_row(y, p):
    r = summarize(y, p)
    return [r["prec"][1], r["rec"][1], r["f1"][1], r["macro_f1"]]


def fmt(values):
    return [f"{v:.3f}" for v in values]


# ---- 1. prior shift ----------------------------------------------------------
def prior_quality(fits, splits):
    """Estimated vs true priors, and (uses target labels) what the prior correction
    would give if the true target prior were known: the most it could contribute."""
    out, rows, oracle_rows = {}, [], []
    for kind in MODEL_NAMES:
        for t in TARGETS:
            y = splits[t]["y"]
            true = np.bincount(y, minlength=3) / len(y)
            for rr_norm, name in [(False, "prior only"), (True, "prior + RR norm")]:
                _, est, infos = predictions(fits, kind, t, name)
                train_prior = fits[(kind, rr_norm, 0)]["train_prior"]
                iters = [i["iterations"] for i in infos]
                done = all(i["converged"] for i in infos)
                out[f"{kind}|{name}|{t}"] = dict(train=train_prior.tolist(), true=true.tolist(),
                                                 estimated=est.tolist(), iterations=iters, converged=done)
                for c, cls in enumerate(cfg.CLASSES):
                    rows.append([MODEL_NAMES[kind], t, name, cls, f"{train_prior[c]:.4f}",
                                 f"{true[c]:.4f}", f"{est[c]:.4f}", max(iters), "yes" if done else "no"])
            seeds = headline_seeds(kind, fits)
            oracle = np.mean([adjust_prior(fits[(kind, False, s)]["post"][t],
                                           fits[(kind, False, s)]["train_prior"], true)
                              for s in seeds], axis=0)
            for cost in (False, True):
                base = "cost rule only" if cost else "uncorrected"
                est_pred = predictions(fits, kind, t, "prior only")[0] if not cost else None
                oracle_rows.append([MODEL_NAMES[kind], t, "cost rule" if cost else "largest posterior",
                                    f"{sveb_row(y, predictions(fits, kind, t, base)[0])[2]:.3f}",
                                    f"{sveb_row(y, est_pred)[2]:.3f}" if est_pred is not None else "-",
                                    f"{sveb_row(y, decide(oracle, cost))[2]:.3f}"])
    text = "## 1. Prior shift\n\n" + md_table(
        ["model", "target", "setting", "class", "train prior", "true prior", "estimated prior",
         "EM iterations", "converged"], rows)
    text += ("\n### Oracle diagnostic (uses target labels; not a usable method)\n\n"
             "SVEB F1 without RR normalisation.\n\n")
    text += md_table(["model", "target", "decision", "no prior correction", "EM prior", "true prior"],
                     oracle_rows)
    return out, text


# ---- 2. RR shift -------------------------------------------------------------
def rr_distributions(splits):
    out, rows = {}, []
    for name, d in splits.items():
        for rr_norm in (False, True):
            pre = rr_absolute(d, rr_norm, log_rr=False)[:, 0]
            q = np.percentile(pre, [5, 25, 50, 75, 95])
            recs = [np.median(pre[d["rec"] == r]) for r in np.unique(d["rec"])]
            label = "normalised" if rr_norm else "raw (s)"
            out[f"{name}|{label}"] = dict(percentiles=q.tolist(), record_median_sd=float(np.std(recs)))
            rows.append([name, label, *fmt(q), f"{np.std(recs):.3f}"])
    text = "\n## 2. RR shift\n\nPre-beat RR interval of all scored beats.\n\n"
    text += md_table(["split", "scale", "p5", "p25", "median", "p75", "p95",
                      "SD of per-record medians"], rows)
    return out, text


def rr_ablation(splits):
    """Which RR features carry the effect of normalisation? Gaussian model only.
    All other frozen features (PCA, shape, context) are the same in every variant."""
    variants = [  # label, absolute RR, normalise it, ratios
        ("a) raw absolute", True, False, False),
        ("b) normalised absolute", True, True, False),
        ("c) ratios only", False, False, True),
        ("d) normalised absolute + ratios", True, True, True),
        ("e) raw absolute + ratios", True, False, True),
    ]
    targets = {t: without_labels(splits[t]) for t in TARGETS}
    out, rows, base = {}, [], {}
    for label, rr_abs, rr_norm, ratios in variants:
        feats = dict(cfg.FEATURES, ratios=ratios, rr_abs=rr_abs)
        m = Pipeline(feats, "gda").fit(splits["DS1"], rr_norm)
        for t in TARGETS:
            y, rec = splits[t]["y"], splits[t]["rec"]
            pred = m.posterior(targets[t]).argmax(axis=1)
            base.setdefault(t, pred)                   # variant a) is the reference
            r = summarize(y, pred)
            ci = bootstrap_ci(y, pred, rec)
            diff = paired_difference(y, pred, base[t], rec)["sveb_f1"]
            out[f"{label}|{t}"] = dict(prec=r["prec"][1], rec=r["rec"][1], f1=r["f1"][1], ci=ci,
                                       vs_raw=diff)
            rows.append([label, t, f"{r['prec'][1]:.3f}", f"{r['rec'][1]:.3f}",
                         ci_text(r["f1"][1], ci["sveb_f1"]),
                         f"{diff['diff']:+.3f} ({diff['ci'][0]:+.3f} to {diff['ci'][1]:+.3f})"])
        print("ablation done:", label, flush=True)
    text = "\n### RR feature ablation (Gaussian model, largest posterior)\n\n"
    text += md_table(["RR features", "target", "SVEB precision", "SVEB recall", "SVEB F1 (95% CI)",
                      "change from a) (paired 95% CI)"], rows)
    return out, text


# ---- 3. is the label-shift assumption reasonable? -----------------------------
def within_class_shift(splits):
    """Uses target labels. Label shift assumes p(x | class) is the same in both
    databases. Measured here as the standardised mean difference from DS1."""
    def matrix(d):
        return np.hstack([rr_absolute(d, False, False), rr_ratios(d, False),
                          shape_features(d["wave"]), context_features(d, False)])
    names = ["pre RR", "post RR", "local RR", "pre/local", "post/local", "pre/post",
             "QRS width 50%", "QRS width 25%", "QRS max", "QRS min", "QRS mean abs",
             "previous beat earliness", "similarity to recent beats"]
    ref, ref_y = matrix(splits["DS1"]), splits["DS1"]["y"]
    other = {t: matrix(splits[t]) for t in TARGETS}
    out, rows = {}, []
    for c, cls in enumerate(cfg.CLASSES):
        a = ref[ref_y == c]
        for t in TARGETS:
            b = other[t][splits[t]["y"] == c]
            pooled = np.sqrt((a.var(axis=0) + b.var(axis=0)) / 2)
            out[f"{cls}|{t}"] = dict(zip(names, ((b.mean(0) - a.mean(0)) / pooled).tolist()))
    for name in names:
        rows.append([name] + [f"{out[f'{cls}|{t}'][name]:+.2f}" for cls in cfg.CLASSES for t in TARGETS])
    text = ("\n## 3. Within-class shift from DS1 (uses target labels)\n\n"
            "Standardised mean difference per class. Values near 0 agree with the label-shift "
            "assumption.\n\n")
    text += md_table(["feature"] + [f"{cls} {t}" for cls in cfg.CLASSES for t in TARGETS], rows)
    return out, text


# ---- 4. where do the INCART SVEB results come from? ---------------------------
def incart_per_record(fits, d):
    preds = {name: predictions(fits, "gda", "INCART", name)[0] for name in SETTINGS}
    header = ["record", "patient", "beats", "sveb_beats"]
    for name in SETTINGS:
        header += [f"{name} precision", f"{name} recall", f"{name} f1"]
    rows = []
    for rec in np.unique(d["rec"]):
        m = d["rec"] == rec
        n_s = int((d["y"][m] == 1).sum())
        row = [f"I{rec:02d}", int(d["patient"][m][0]), int(m.sum()), n_s]
        for name in SETTINGS:
            r = summarize(d["y"][m], preds[name][m])
            # recall and F1 mean nothing for a record without SVEB beats
            row += [f"{r['prec'][1]:.3f}", f"{r['rec'][1]:.3f}" if n_s else "",
                    f"{r['f1'][1]:.3f}" if n_s else ""]
        rows.append(row)
    write_csv(os.path.join(cfg.RESULTS_DIR, "incart_per_record.csv"), header, rows)


def exclusions(fits, splits):
    """Metrics without particular records. The models and the EM estimates are the
    same as in the main run; only the scored beats change."""
    inc = splits["INCART"]
    total = (inc["y"] == 1).sum()
    share = float(((np.isin(inc["rec"], [33, 34])) & (inc["y"] == 1)).sum() / total)
    cases = [("INCART", "without I33 and I34", [33, 34]), ("DS2", "without record 202", [202])]
    out, text = dict(share_i33_i34=share), "\n## 4. Sensitivity to particular records\n\n"
    text += f"I33 and I34 (one patient) hold {100 * share:.1f}% of INCART SVEB beats. "
    text += "Record 202 shares its subject with DS1 record 201.\n"
    for t, label, drop in cases:
        d = splits[t]
        keep = ~np.isin(d["rec"], drop)
        rows = []
        for kind in MODEL_NAMES:
            base = predictions(fits, kind, t, "uncorrected")[0][keep]
            for name in SETTINGS:
                pred = predictions(fits, kind, t, name)[0][keep]
                y, rec = d["y"][keep], d["rec"][keep]
                v = sveb_row(y, pred)
                ci = bootstrap_ci(y, pred, rec)["sveb_f1"]
                diff = paired_difference(y, pred, base, rec)["sveb_f1"]
                out[f"{kind}|{name}|{t} {label}"] = dict(prec=v[0], rec=v[1], f1=v[2], macro_f1=v[3],
                                                         ci=ci, vs_uncorrected=diff)
                change = "-" if name == "uncorrected" else (
                    f"{diff['diff']:+.3f} ({diff['ci'][0]:+.3f} to {diff['ci'][1]:+.3f})")
                rows.append([MODEL_NAMES[kind], name, f"{v[0]:.3f}", f"{v[1]:.3f}",
                             ci_text(v[2], ci), change, f"{v[3]:.3f}"])
        text += f"\n### {t} {label}\n\n" + md_table(
            ["model", "setting", "SVEB precision", "SVEB recall", "SVEB F1 (95% CI)",
             "change in SVEB F1", "macro-F1"], rows)
    return out, text


# ---- 5. cost sensitivity ------------------------------------------------------
def cost_sensitivity(fits, splits):
    out, rows = {}, []
    for kind in MODEL_NAMES:
        for t in TARGETS:
            for miss in sorted(set(cfg.SENSITIVITY_COSTS + [cfg.MISS_COST])):
                for name in ["cost rule only", "prior + RR + cost"]:
                    v = sveb_row(splits[t]["y"], predictions(fits, kind, t, name, miss=miss)[0])
                    out[f"{kind}|{name}|{t}|{miss:g}"] = v
                    tag = f"{miss:g}" + (" (headline)" if miss == cfg.MISS_COST else "")
                    rows.append([MODEL_NAMES[kind], t, name, tag, *fmt(v)])
    text = ("\n## 5. Cost sensitivity (not used to choose anything; the headline stays "
            f"{cfg.MISS_COST:g})\n\n")
    text += md_table(["model", "target", "setting", "miss cost", "SVEB precision", "SVEB recall",
                      "SVEB F1", "macro-F1"], rows)
    return out, text


# ---- 6. MLP seeds -------------------------------------------------------------
def mlp_seeds(fits, splits):
    seeds = sorted(s for k, rr, s in fits if k == "mlp" and not rr)
    out, rows = {}, []
    for t in TARGETS:
        for name in SETTINGS:
            vals = np.array([sveb_row(splits[t]["y"], predictions(fits, "mlp", t, name, seeds=[s])[0])
                             for s in seeds])
            mean, sd = vals.mean(axis=0), vals.std(axis=0, ddof=1)
            out[f"{name}|{t}"] = dict(mean=mean.tolist(), sd=sd.tolist(), per_seed=vals.tolist())
            rows.append([t, name] + [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean, sd)])
    text = f"\n## 6. MLP over {len(seeds)} seeds (mean ± SD of single models)\n\n"
    text += md_table(["target", "setting", "SVEB precision", "SVEB recall", "SVEB F1", "macro-F1"], rows)
    return out, text


def main():
    splits = load_splits()
    fits = load_posteriors(os.path.join(cfg.RESULTS_DIR, "posteriors.npz"))
    for (_, _, _), f in fits.items():
        for t in TARGETS:
            assert len(f["post"][t]) == len(splits[t]["y"]), "posteriors.npz is out of date"

    results, text = {}, "# Supplementary analyses\n\n"
    steps = [("priors", lambda: prior_quality(fits, splits)),
             ("rr_distributions", lambda: rr_distributions(splits)),
             ("rr_ablation", lambda: rr_ablation(splits)),
             ("within_class_shift", lambda: within_class_shift(splits)),
             ("exclusions", lambda: exclusions(fits, splits)),
             ("cost_sensitivity", lambda: cost_sensitivity(fits, splits)),
             ("mlp_seeds", lambda: mlp_seeds(fits, splits))]
    for key, step in steps:
        results[key], section = step()
        text += section
        print("done:", key, flush=True)
    incart_per_record(fits, splits["INCART"])
    with open(os.path.join(cfg.RESULTS_DIR, "analysis.json"), "w") as f:
        json.dump(results, f, indent=1)
    write_text(os.path.join(cfg.RESULTS_DIR, "analysis.md"), text)


if __name__ == "__main__":
    main()
