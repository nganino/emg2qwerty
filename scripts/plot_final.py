"""Final report figures. Run from the repo root (PYTHONPATH=.;scripts):
    python scripts/plot_final.py
"""

import matplotlib.pyplot as plt
import numpy as np

from plot_report import AUX08, FINGER_SMOOTH, decoded
from plot_sweeps import BASE, CAT, DO, INK2, NS, SURFACE, WD, curve, ema, get, save

BASELINE = "2026-11-22/18-15-09"
RUNS = {  # label -> run, color
    "Baseline": (BASELINE, BASE),
    "Dropout": (DO[0.2], CAT[0]),
    "Dropout + weight decay": (WD[0.3], CAT[2]),
    "Dropout + multi-task": (AUX08, CAT[1]),
}


def bar_labels(ax, bars):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}",
                ha="center", va="bottom", fontsize=9, color=INK2)


def fig1_curves():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for lab, (rel, c) in RUNS.items():
        x, yt = curve(get(rel), "train/CER")
        _, yv = curve(get(rel), "val/CER")
        axs[0].plot(x, ema(yt), color=c, label=lab)
        axs[1].plot(x, ema(yv), color=c, label=lab)
    axs[0].set_title("Training")
    axs[1].set_title("Validation")
    axs[0].set_ylabel("CER (%)")
    axs[0].set_yscale("log")
    axs[0].set_ylim(2, 60)
    axs[0].set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    axs[0].minorticks_off()
    axs[1].set_ylim(15, 35)
    for ax in axs:
        ax.set_xlabel("epoch")
    axs[1].legend()
    fig.tight_layout()
    save(fig, "final_1_curves.png")


def fig2_regularisation():
    d = [decoded(rel) for rel, _ in RUNS.values()]
    x, w = np.arange(len(d)), 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    bar_labels(ax, ax.bar(x - w / 2, [r["greedy"]["CER"] for r in d], w, color=CAT[0],
                          edgecolor=SURFACE, linewidth=2, label="Greedy"))
    bar_labels(ax, ax.bar(x + w / 2, [r["beam"]["CER"] for r in d], w, color=CAT[1],
                          edgecolor=SURFACE, linewidth=2, label="Beam search + LM"))
    ax.set_xticks(x, ["Baseline", "Dropout", "Dropout\n+ weight decay", "Dropout\n+ multi-task"])
    ax.set_ylabel("test CER (%)")
    ax.set_ylim(0, 27)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2)
    fig.tight_layout()
    save(fig, "final_2_regularisation.png")


def fig3_smoothing():
    variants = {"No smoothing": WD[0.3], "Physical-neighbour\nsmoothing": NS[0.2],
                "Same-finger\nsmoothing": FINGER_SMOOTH}
    d = [decoded(rel) for rel in variants.values()]
    x, w = np.arange(len(d)), 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    bar_labels(ax, ax.bar(x - w / 2, [r["greedy"]["CER"] for r in d], w, color=CAT[0],
                          edgecolor=SURFACE, linewidth=2, label="Greedy"))
    bar_labels(ax, ax.bar(x + w / 2, [r["beam"]["CER"] for r in d], w, color=CAT[1],
                          edgecolor=SURFACE, linewidth=2, label="Beam search + LM"))
    ax.set_xticks(x, list(variants))
    ax.set_ylabel("test CER (%)")
    ax.set_ylim(0, 25)
    ax.grid(axis="x", visible=False)
    ax.legend()
    fig.tight_layout()
    save(fig, "final_3_smoothing.png")


def fig4_confusions(n_pairs=20):
    """Confusion counts among the characters in the most common substitutions of the model
    smoothing is built on (dropout + weight decay), greedy decoding on test. Keys are ordered
    along the keyboard; outlined cells are physical neighbours."""
    from collections import Counter

    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    from plot_report import POS, sub_category, substitutions
    from plot_sweeps import BLUE_RAMP, INK

    subs, _ = substitutions(WD[0.3])
    top = Counter((t, p) for t, p in subs if t != p).most_common(n_pairs)
    chars = sorted({c for (t, p), _ in top for c in (t, p)},
                   key=lambda c: (POS[c][1], POS[c][0]) if c in POS else (9, 0))
    idx = {c: i for i, c in enumerate(chars)}
    cnt = Counter(subs)
    M = np.array([[cnt[(t, p)] if t != p else np.nan for p in chars] for t in chars], float)
    adj_share = 100 * sum(sub_category(t, p) == "adjacent key" for t, p in subs) / len(subs)

    cmap = LinearSegmentedColormap.from_list("seq", [SURFACE] + BLUE_RAMP)
    cmap.set_bad("#e6e5e1")
    fig, ax = plt.subplots(figsize=(6.6, 6))
    im = ax.imshow(M, cmap=cmap, vmin=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.03)
    cb.set_label("count")
    cb.outline.set_visible(False)
    lab = [c if c != " " else "␣" for c in chars]
    ax.set_xticks(range(len(chars)), lab)
    ax.set_yticks(range(len(chars)), lab)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{adj_share:.0f}% of substitutions are physically adjacent keys",
                 loc="center", y=-0.08, fontsize=10, fontweight="normal", color=INK2)
    fig.tight_layout()
    save(fig, "final_4_confusions.png")


if __name__ == "__main__":
    fig1_curves()
    fig2_regularisation()
    fig3_smoothing()
    fig4_confusions()
