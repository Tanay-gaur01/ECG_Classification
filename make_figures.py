"""All figures and the consolidated CSV table. Run after run_real.py and run_analysis.py."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import config as cfg
from corrections import decide
from data import load_splits
from experiments import GRID, EXTRA_GRID
from features import rr_absolute
from metrics import summarize
from report_tables import MODEL_NAMES, write_csv
from run_analysis import load_posteriors

# first slots of a colour-blind-checked palette; a colour always means the same split
COLORS = {"DS1": "#00b894", "DS2": "#257de0", "INCART": "#f47230"}
INK, GREY, GRID_C = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
SHORT = [name for name, *_ in GRID]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 180, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(cfg.FIG_DIR, name))
    plt.close(fig)
    print("wrote", name)


def recessive_grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID_C, linewidth=0.8)
    ax.set_axisbelow(True)


def f1_dots(res):
    """SVEB F1 with 95% CI for each setting; dots instead of bars so the CIs stay readable."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True, sharex=True)
    y = np.arange(len(SHORT))
    for ax, (kind, title) in zip(axes, MODEL_NAMES.items()):
        for t, off in [("DS2", -0.16), ("INCART", 0.16)]:
            rs = [res[f"{kind}|{n}|{t}"] for n in SHORT]
            v = np.array([r["f1"][1] for r in rs])
            ci = np.array([r["ci"]["sveb_f1"] for r in rs])
            ax.hlines(y + off, ci[:, 0], ci[:, 1], color=COLORS[t], linewidth=2)
            ax.plot(v, y + off, "o", color=COLORS[t], markersize=7, label=t,
                    markeredgecolor="white", markeredgewidth=1)
            for yy, val, hi in zip(y + off, v, ci[:, 1]):
                ax.text(hi + 0.012, yy, f"{val:.2f}", va="center", fontsize=7, color=GREY)
        ax.set_title(title)
        ax.set_xlabel("SVEB F1 (95% CI, records resampled)")
        recessive_grid(ax)
    axes[0].set_yticks(y, SHORT)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, min(1.0, axes[0].get_xlim()[1] + 0.06))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.55, -0.06))
    save(fig, "sveb_f1_by_correction.png")


def paired_changes(res):
    names = SHORT[1:]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True, sharex=True)
    y = np.arange(len(names))
    for ax, (kind, title) in zip(axes, MODEL_NAMES.items()):
        for t, off in [("DS2", -0.16), ("INCART", 0.16)]:
            d = [res[f"{kind}|{n}|{t}"]["vs_uncorrected"]["sveb_f1"] for n in names]
            v = np.array([x["diff"] for x in d])
            ci = np.array([x["ci"] for x in d])
            ax.hlines(y + off, ci[:, 0], ci[:, 1], color=COLORS[t], linewidth=2)
            ax.plot(v, y + off, "o", color=COLORS[t], markersize=7, label=t,
                    markeredgecolor="white", markeredgewidth=1)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("change in SVEB F1 from uncorrected (paired 95% CI)")
        recessive_grid(ax)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[1].legend(loc="best")
    save(fig, "sveb_f1_change.png")


def cost_tradeoff(fits, splits):
    """SVEB precision against recall as the miss cost goes from 1 to 20. No other correction."""
    costs = np.unique(np.concatenate([np.linspace(1, 20, 77), [2, 5, 10]]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, sharex=True)
    for ax, (kind, title) in zip(axes, MODEL_NAMES.items()):
        seeds = cfg.MLP_ENSEMBLE_SEEDS if kind == "mlp" else [0]
        for t in ["DS2", "INCART"]:
            post = np.mean([fits[(kind, False, s)]["post"][t] for s in seeds], axis=0)
            pts = {c: summarize(splits[t]["y"], decide(post, True, c)) for c in costs}
            rec = [pts[c]["rec"][1] for c in costs]
            pre = [pts[c]["prec"][1] for c in costs]
            ax.plot(rec, pre, color=COLORS[t], linewidth=2, label=t)
            for c, marker in [(1, "o"), (5, "D"), (10, "s")]:
                ax.plot(pts[c]["rec"][1], pts[c]["prec"][1], marker, color=COLORS[t], markersize=7,
                        markeredgecolor="white", markeredgewidth=1)
        ax.set_title(title)
        ax.set_xlabel("SVEB recall")
        recessive_grid(ax, "both")
    axes[0].set_ylabel("SVEB precision")
    handles = [plt.Line2D([], [], color=COLORS[t], linewidth=2, label=t) for t in ["DS2", "INCART"]]
    handles += [plt.Line2D([], [], color=GREY, marker=m, linestyle="", label=lab)
                for m, lab in [("o", "cost 1"), ("D", "cost 5 (headline)"), ("s", "cost 10")]]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08))
    save(fig, "cost_precision_recall.png")


def confusion_grid(res, kind, target):
    """Uncorrected next to every correction. Colour = share of the true class."""
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for ax, name in zip(axes.flat, SHORT):
        cm = np.array(res[f"{kind}|{name}|{target}"]["cm"])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]:.0%}", ha="center", va="center",
                        fontsize=8, color="white" if share[i, j] > 0.5 else INK)
        ax.set_xticks(range(3), cfg.CLASSES)
        ax.set_yticks(range(3), cfg.CLASSES)
        ax.set_title(name)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.suptitle(f"{MODEL_NAMES[kind]} on {target}", color=INK)
    fig.tight_layout()
    save(fig, f"confusion_{kind}_{target.lower()}.png")


def priors_plot(analysis):
    """True against EM-estimated share of each ectopic class."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    labels = [(k, t) for t in ["DS2", "INCART"] for k in MODEL_NAMES]
    for ax, (c, cls) in zip(axes, [(1, "SVEB"), (2, "VEB")]):
        for i, (kind, t) in enumerate(labels):
            p = analysis["priors"][f"{kind}|prior only|{t}"]
            ax.hlines(i, *sorted([p["true"][c], p["estimated"][c]]), color=GRID_C, linewidth=2)
            for key, marker, face in [("train", "|", GREY), ("true", "o", COLORS[t]),
                                      ("estimated", "D", "white")]:
                ax.plot(p[key][c], i, marker, color=COLORS[t] if key != "train" else GREY,
                        markerfacecolor=face, markersize=11 if key == "train" else 7)
        ax.set_yticks(range(len(labels)), [f"{t}, {MODEL_NAMES[k]}" for k, t in labels])
        ax.invert_yaxis()
        ax.set_title(f"{cls} share")
        ax.set_xlim(left=0)
        recessive_grid(ax)
    axes[1].set_yticklabels([])
    handles = [plt.Line2D([], [], color=GREY, linestyle="", marker=m, markerfacecolor=f, label=lab)
               for m, f, lab in [("|", GREY, "training (DS1)"), ("o", GREY, "true target"),
                                 ("D", "white", "EM estimate")]]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    save(fig, "priors_true_vs_estimated.png")


def rr_plot(splits):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    for ax, rr_norm, label, hi in [(axes[0], False, "pre-beat RR (s)", 1.6),
                                   (axes[1], True, "pre-beat RR / record median", 2.0)]:
        bins = np.linspace(0.2, hi, 80)
        for name, d in splits.items():
            ax.hist(rr_absolute(d, rr_norm, False)[:, 0], bins=bins, density=True,
                    histtype="step", linewidth=2, color=COLORS[name], label=name)
        ax.set_xlabel(label)
        recessive_grid(ax, "y")
    axes[0].set_ylabel("density of beats")
    axes[1].legend()
    save(fig, "rr_distributions.png")


def mean_beats(splits):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    t = (np.arange(cfg.WIN) - cfg.PRE) / cfg.FS
    for ax, (c, cls) in zip(axes, enumerate(cfg.CLASSES)):
        for name, d in splits.items():
            ax.plot(t, d["wave"][d["y"] == c].mean(axis=0), color=COLORS[name], linewidth=2, label=name)
        ax.set_title(f"mean {cls} beat")
        ax.set_xlabel("time from R peak (s)")
        recessive_grid(ax, "y")
    axes[0].set_ylabel("amplitude (SD units)")
    axes[2].legend()
    save(fig, "mean_beats.png")


def consolidated_csv(res):
    header = ["model", "target", "setting", "in_main_grid", "sveb_precision", "sveb_recall", "sveb_f1",
              "sveb_f1_lo", "sveb_f1_hi", "sveb_f1_lo_by_patient", "sveb_f1_hi_by_patient",
              "change_vs_uncorrected", "change_lo", "change_hi", "macro_f1", "macro_f1_lo",
              "macro_f1_hi"]
    main = {n for n, *_ in GRID}
    rows = []
    for kind in MODEL_NAMES:
        for t in ["DS2", "INCART"]:
            for name, *_ in GRID + EXTRA_GRID:
                r = res[f"{kind}|{name}|{t}"]
                d = r.get("vs_uncorrected", {}).get("sveb_f1")
                nums = [r["prec"][1], r["rec"][1], r["f1"][1], *r["ci"]["sveb_f1"],
                        *r["ci_by_patient"]["sveb_f1"]]
                change = [d["diff"], *d["ci"]] if d else ["", "", ""]
                nums += change + [r["macro_f1"], *r["ci"]["macro_f1"]]
                rows.append([MODEL_NAMES[kind], t, name, "yes" if name in main else "no"]
                            + [x if x == "" else f"{x:.3f}" for x in nums])
    write_csv(os.path.join(cfg.RESULTS_DIR, "main_results.csv"), header, rows)


def main():
    os.makedirs(cfg.FIG_DIR, exist_ok=True)
    with open(os.path.join(cfg.RESULTS_DIR, "main_results.json")) as f:
        res = json.load(f)["results"]
    with open(os.path.join(cfg.RESULTS_DIR, "analysis.json")) as f:
        analysis = json.load(f)
    splits = load_splits()
    fits = load_posteriors(os.path.join(cfg.RESULTS_DIR, "posteriors.npz"))
    f1_dots(res)
    paired_changes(res)
    cost_tradeoff(fits, splits)
    for kind in MODEL_NAMES:
        for target in ["DS2", "INCART"]:
            confusion_grid(res, kind, target)
    priors_plot(analysis)
    rr_plot(splits)
    mean_beats(splits)
    consolidated_csv(res)


if __name__ == "__main__":
    main()
