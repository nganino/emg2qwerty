"""Summarize hyperparameter sweeps and the finger-prior auxiliary-loss runs.

Reads TensorBoard event files + results.json under logs/ and writes figures to
figures/. Run from the repo root:  python scripts/plot_sweeps.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
OUT = ROOT / "figures"

# ---------------------------------------------------------------- palette
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8985"
GRID = "#e6e5e1"
BASE = "#8a8985"  # neutral gray for reference / baseline
BLUE_RAMP = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})


def ramp(n: int) -> list[str]:
    idx = np.linspace(0, len(BLUE_RAMP) - 1, n).round().astype(int)
    return [BLUE_RAMP[i] for i in idx]


# ---------------------------------------------------------------- loading
def load(rel: str) -> dict:
    run = LOGS / rel
    ea = EventAccumulator(str(run / "lightning_logs" / "version_0"), size_guidance={"scalars": 0})
    ea.Reload()
    s = {t: np.array([(e.step, e.value) for e in ea.Scalars(t)]) for t in ea.Tags()["scalars"]}
    # map step -> epoch using the "epoch" scalar so val curves are plotted per epoch
    ep = s["epoch"]
    step2ep = dict(zip(ep[:, 0], ep[:, 1]))
    out = {"scalars": s, "step2ep": step2ep}
    res = run / "results.json"
    out["results"] = json.loads(res.read_text()) if res.exists() else None
    return out


def curve(run: dict, tag: str, per_epoch: bool = True):
    a = run["scalars"].get(tag)
    if a is None or len(a) == 0:
        return None, None
    if tag.startswith(("val/", "train/CER")) and per_epoch:
        # last val point is a duplicate logged by trainer.validate() after fit
        n = len(next(v for k, v in run["scalars"].items() if k.startswith("lr-")))
        a = a[:n]
        return np.arange(len(a)), a[:, 1]
    return a[:, 0], a[:, 1]


def test_metric(run: dict, key: str = "CER") -> float | None:
    r = run["results"]
    if r is None:
        t = run["scalars"].get(f"test/{key}")
        return None if t is None else float(t[-1, 1])
    return float(r["test_metrics"][0][f"test/{key}"])


def val_best(run: dict) -> float | None:
    r = run["results"]
    return None if r is None else float(r["val_metrics"][0]["val/CER"])


def ema(y, a=0.6):
    out, m = [], y[0]
    for v in y:
        m = a * m + (1 - a) * v
        out.append(m)
    return np.array(out)


# ---------------------------------------------------------------- runs
KW = {8: "2026-11-25/09-05-28/job0_module.kernel_width=8",
      16: "2026-11-25/09-05-28/job1_module.kernel_width=16",
      32: "2026-11-25/09-05-28/job2_module.kernel_width=32",
      48: "2026-11-25/09-05-28/job3_module.kernel_width=48",
      64: "2026-11-25/09-05-28/job4_module.kernel_width=64"}
KW_PADDED = {48: "2026-11-29/14-54-51/job0_datamodule.padding=[2800,200],module.kernel_width=48",
             64: "2026-11-29/15-44-45/job0_datamodule.padding=[3850,200],module.kernel_width=64"}
WU = {w: f"2026-11-25/13-18-25/job{i}_lr_scheduler.scheduler.warmup_epochs={w}"
      for i, w in enumerate([0, 1, 2, 5, 10])}
DO = {0.1: "2026-11-29/17-56-29/job0_module.dropout=0.1",
      0.2: "2026-11-29/17-56-29/job1_module.dropout=0.2",
      0.3: "2026-11-29/17-56-29/job2_module.dropout=0.3",
      0.4: "2026-11-29/17-56-29/job3_module.dropout=0.4"}
DO_EXTRA_02 = "2026-11-29/16-57-38_dropout_20percent"
# Baseline (kw=32, warmup=10, no dropout, padding [1800,200]) was trained several times
BASELINES = {"2026-11-22/18-15-09": "2026-11-25/08-18-44",  # train run -> its eval-only run
             "2026-11-25/08-20-46": None, KW[32]: None, WU[10]: None}
LR_1E2 = "2026-11-23/22-42-36"
AUX = {"finger+hand aux, λ≈0.3": "2026-12-01/11-04-00",
       "finger+hand aux, λ=0.8": "2026-12-01/11-56-52"}
AUX_LAMBDA = {"finger+hand aux, λ≈0.3": 0.3, "finger+hand aux, λ=0.8": 0.8}

R = {}


def get(rel):
    if rel not in R:
        R[rel] = load(rel)
    return R[rel]


def baseline_test_cers():
    vals = []
    for tr, ev in BASELINES.items():
        vals.append(test_metric(get(ev)) if ev else test_metric(get(tr)))
    return np.array(vals)


def baseline_band(ax, label=True):
    b = baseline_test_cers()
    ax.axhspan(b.min(), b.max(), color=BASE, alpha=0.15, lw=0)
    ax.axhline(b.mean(), color=BASE, lw=1.2, ls="--")
    if label:
        ax.text(0.99, 0.98, f"dashed = baseline mean {b.mean():.1f}\nband = range of {len(b)} identical runs",
                transform=ax.transAxes, va="top", ha="right", color=INK2, fontsize=8)


def bar_panel(ax, labels, values, colors, title, annotate=True, ylim=None):
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, width=0.7, edgecolor=SURFACE, linewidth=2)
    ax.set_xticks(x, labels)
    ax.set_title(title)
    ax.set_ylabel("test CER (%)")
    ax.grid(axis="x", visible=False)
    if ylim:
        ax.set_ylim(*ylim)
    if annotate:
        for xi, v in zip(x, values):
            ax.text(xi, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK2)


def val_cer_panel(ax, runs: dict, colors, title, ylim=(10, 60), smooth=True):
    for (lab, rel), c in zip(runs.items(), colors):
        x, y = curve(get(rel), "val/CER")
        ax.plot(x, ema(y) if smooth else y, color=c, label=lab)
    ax.set_ylim(*ylim)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val CER (%)" + (", EMA-smoothed" if smooth else ""))
    ax.set_title(title)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- figures
def fig_overview():
    groups = [
        ("baseline\n(kw32, wu10)", [("run %d" % (i + 1), r) for i, r in enumerate(BASELINES)]),
        ("kernel width\n(pad 1800)", [(f"kw{k}", r) for k, r in KW.items()]),
        ("kernel width\n(pad ∝ RF)", [(f"kw{k}", r) for k, r in KW_PADDED.items()]),
        ("warmup\nepochs", [(f"wu{w}", r) for w, r in WU.items()]),
        ("dropout", [(f"p{p}", r) for p, r in DO.items()] + [("p0.2\n(rep)", DO_EXTRA_02)]),
        ("finger aux\n(+p0.2)", [("λ≈0.3", AUX["finger+hand aux, λ≈0.3"]), ("λ=0.8", AUX["finger+hand aux, λ=0.8"])]),
    ]
    colors = [BASE, CAT[0], CAT[0], CAT[2], CAT[3], CAT[1]]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    x0, ticks, ticklabels, centers = 0, [], [], []
    for (gname, runs), c in zip(groups, colors):
        xs = []
        for lab, rel in runs:
            ev = BASELINES.get(rel)
            v = test_metric(get(ev)) if ev else test_metric(get(rel))
            clipped = v > 40
            ax.bar(x0, min(v, 40), color=c, width=0.75, edgecolor=SURFACE, linewidth=2,
                   hatch="//" if clipped else None)
            if clipped:
                ax.text(x0, 38.5, f"diverged\n{v:.1f}", ha="center", va="top", fontsize=7.5, color=INK,
                        bbox=dict(fc=SURFACE, ec="none", pad=1.5))
            else:
                ax.text(x0, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
            ticks.append(x0)
            ticklabels.append(lab)
            xs.append(x0)
            x0 += 1
        centers.append((np.mean(xs), gname))
        x0 += 0.8
    baseline_band(ax)
    ax.set_xticks(ticks, ticklabels, fontsize=8)
    for cx, g in centers:
        ax.text(cx, -0.17, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color=INK)
    ax.set_ylim(15, 41)
    ax.set_ylabel("test CER (%)  (lower is better)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Test CER for every run (greedy decoding, single user)", pad=10)
    save(fig, "00_overview_test_cer.png")


def fig_kernel_width():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    cols = ramp(5)
    val_cer_panel(axs[0], {f"kw={k}": r for k, r in KW.items()}, cols, "Val CER, padding [1800, 200]")
    axs[0].legend(ncol=2, fontsize=8)
    pad_cols = [cols[3], cols[4]]
    for (k, rel), c in zip(KW_PADDED.items(), pad_cols):
        x, y = curve(get(rel), "val/CER"); axs[1].plot(x, ema(y), color=c, label=f"kw={k}, padding ∝ RF")
        x, y = curve(get(KW[k]), "val/CER"); axs[1].plot(x, ema(y), color=c, ls=":", lw=1.5, label=f"kw={k}, padding 1800")
    x, y = curve(get(KW[32]), "val/CER"); axs[1].plot(x, ema(y), color=BASE, lw=1.5, label="kw=32 (ref)")
    axs[1].set_ylim(10, 60); axs[1].set_xlabel("epoch"); axs[1].set_ylabel("val CER (%), EMA-smoothed")
    axs[1].set_title("Fixing left padding to cover the receptive field"); axs[1].legend(fontsize=8, loc="upper right")

    labels = ["8", "16", "32", "48", "64", "48\npad", "64\npad"]
    vals = [test_metric(get(KW[k])) for k in KW] + [test_metric(get(KW_PADDED[k])) for k in KW_PADDED]
    bar_panel(axs[2], labels, vals, cols + pad_cols, "Test CER vs kernel width", ylim=(15, 40))
    for p in axs[2].patches[5:]:
        p.set_hatch("//")
    baseline_band(axs[2])
    axs[2].set_xlabel("kernel width (hatched = padding [2800/3850, 200])")
    fig.suptitle("Sweep 1 · TDS kernel width   (RF = 4·(kw−1)+1 frames × 16 samples; kw32 → 2000 samples = 1800+200 padding)",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "01_kernel_width.png")


def fig_warmup():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    cols = ramp(5)
    runs = {f"warmup={w}": r for w, r in WU.items()}
    for (lab, rel), c in zip(runs.items(), cols):
        x, y = curve(get(rel), next(k for k in get(rel)["scalars"] if k.startswith("lr-")))
        axs[0].plot(np.arange(len(y)), y, color=c, label=lab)
    axs[0].set_title("LR schedule"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("learning rate")
    axs[0].legend(fontsize=8)
    val_cer_panel(axs[1], runs, cols, "Val CER", ylim=(10, 100))
    axs[1].annotate("warmup=0 never escapes\nthe all-blank solution", xy=(60, 92), fontsize=8, color=INK2)
    labels = [str(w) for w in WU]
    vals = [test_metric(get(r)) for r in WU.values()]
    bar_panel(axs[2], labels, [min(v, 40) for v in vals], cols, "Test CER vs warmup epochs", annotate=False, ylim=(15, 40))
    for i, v in enumerate(vals):
        axs[2].text(i, min(v, 40) + 0.3 if v < 40 else 38, f"{v:.1f}", ha="center", va="bottom", fontsize=8,
                    color=SURFACE if v > 40 else INK2)
    baseline_band(axs[2]); axs[2].set_xlabel("warmup epochs")
    fig.suptitle("Sweep 2 · LR warmup (peak lr 1e-3, cosine)", x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "02_warmup.png")


def fig_dropout():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    cols = ramp(4)
    runs = {"p=0 (baseline)": KW[32], **{f"p={p}": r for p, r in DO.items()}}
    allc = [BASE] + cols
    # generalization gap: val loss - train loss (epoch-averaged train loss is not logged; use val/loss vs train/CER gap)
    for (lab, rel), c in zip(runs.items(), allc):
        x, yt = curve(get(rel), "train/CER"); _, yv = curve(get(rel), "val/CER")
        axs[0].plot(x, ema(yv - yt), color=c, label=lab)
    axs[0].axhline(0, color=INK2, lw=0.8)
    axs[0].set_title("Generalization gap: val CER − train CER"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("CER gap (pts), EMA")
    axs[0].legend(fontsize=8); axs[0].set_ylim(-5, 25)
    val_cer_panel(axs[1], runs, allc, "Val CER (zoomed)", ylim=(15, 35))
    labels = ["0"] + [str(p) for p in DO] + ["0.2\nrep"]
    vals = [test_metric(get(KW[32]))] + [test_metric(get(r)) for r in DO.values()] + [test_metric(get(DO_EXTRA_02))]
    bar_panel(axs[2], labels, vals, allc + [cols[1]], "Test CER vs dropout", ylim=(18, 25))
    axs[2].patches[-1].set_hatch("//")
    baseline_band(axs[2]); axs[2].set_xlabel("dropout p (before & after encoder)")
    fig.suptitle("Sweep 3 · Dropout (kw32, warmup 10)", x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "03_dropout.png")


def fig_aux():
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.2))
    ref = {"dropout 0.2 (no aux)": DO[0.2], "dropout 0.2 rep (no aux)": DO_EXTRA_02}
    cols = {"dropout 0.2 (no aux)": BASE, "dropout 0.2 rep (no aux)": "#b5b4ae",
            "finger+hand aux, λ≈0.3": CAT[0], "finger+hand aux, λ=0.8": CAT[1]}
    runs = {**ref, **AUX}

    ax = axs[0, 0]
    for lab, rel in runs.items():
        x, y = curve(get(rel), "val/CER"); ax.plot(x, ema(y), color=cols[lab], label=lab, lw=2 if "aux" in lab else 1.5)
    ax.set_ylim(15, 35); ax.set_title("Val CER"); ax.set_xlabel("epoch"); ax.set_ylabel("val CER (%), EMA"); ax.legend(fontsize=8)

    ax = axs[0, 1]
    for lab, rel in runs.items():
        x, y = curve(get(rel), "val/loss")
        if lab in AUX_LAMBDA:
            _, a = curve(get(rel), "val/aux_loss"); y = y - AUX_LAMBDA[lab] * a
        ax.plot(x, ema(y), color=cols[lab], label=lab, lw=2 if "aux" in lab else 1.5)
    ax.set_ylim(0.6, 1.6); ax.set_title("Val character-CTC loss (aux term removed)")
    ax.set_xlabel("epoch"); ax.set_ylabel("CTC loss, EMA")

    ax = axs[0, 2]
    for lab, rel in AUX.items():
        x, y = curve(get(rel), "val/aux_loss"); ax.plot(x, y, color=cols[lab], label=f"{lab} · val")
        s, t = curve(get(rel), "train/aux_loss", per_epoch=False)
        ax.plot(s / s.max() * x.max(), t, color=cols[lab], lw=1, alpha=0.5, label=f"{lab} · train")
    ax.set_title("Aux loss (finger CTC + hand CTC)"); ax.set_xlabel("epoch"); ax.set_ylabel("aux loss"); ax.legend(fontsize=8)
    ax.set_ylim(0, 3)

    ax = axs[1, 0]
    labs = list(runs)
    vals = [test_metric(get(runs[l])) for l in labs]
    bar_panel(ax, ["p0.2", "p0.2\nrep", "aux\nλ≈0.3", "aux\nλ=0.8"], vals, [cols[l] for l in labs], "Test CER", ylim=(18, 25))
    baseline_band(ax)

    ax = axs[1, 1]
    comps = ["IER", "DER", "SER"]
    w = 0.2
    for i, l in enumerate(labs):
        v = [test_metric(get(runs[l]), k) for k in comps]
        ax.bar(np.arange(3) + (i - 1.5) * w, v, width=w, color=cols[l], edgecolor=SURFACE, linewidth=1.5, label=l)
    ax.set_xticks(np.arange(3), ["insertions", "deletions", "substitutions"])
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Test error breakdown"); ax.set_ylabel("% of reference chars"); ax.grid(axis="x", visible=False)

    ax = axs[1, 2]
    for lab, rel in runs.items():
        x, yt = curve(get(rel), "train/CER"); _, yv = curve(get(rel), "val/CER")
        ax.plot(x, ema(yt), color=cols[lab], lw=2 if "aux" in lab else 1.5, label=lab)
    ax.set_ylim(0, 40); ax.set_title("Train CER (fit capacity)"); ax.set_xlabel("epoch"); ax.set_ylabel("train CER (%), EMA")

    fig.suptitle("Finger/hand-prior auxiliary CTC heads vs. matched dropout-0.2 baseline   "
                 "(λ≈0.3 inferred from logged losses; λ=0.8 is the current code)",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "04_finger_aux.png")


WD = {wd: f"2026-12-02/15-40-39/job{i}_module.aux_loss_weight=0,optimizer.weight_decay={wd},optimizer=adamw"
      for i, wd in enumerate([0.01, 0.05, 0.1, 0.3])}
WD[0.5] = "2026-12-02/18-51-23"
NS = {eps: f"2026-12-02/19-29-25/job{i}_module.aux_loss_weight=0,module.neighbor_smoothing={eps},"
           "optimizer.weight_decay=0.3,optimizer=adamw" for i, eps in enumerate([0.05, 0.1, 0.2])}


def fig_neighbor_smoothing():
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.3), gridspec_kw={"width_ratios": [1.1, 1.1, 1.1, 1]})
    cols = ramp(3)
    runs = {"ε=0 (AdamW wd 0.3)": WD[0.3], **{f"ε={e}": r for e, r in NS.items()}}
    allc = [BASE] + cols
    for (lab, rel), c in zip(runs.items(), allc):
        x, yt = curve(get(rel), "train/CER"); _, yv = curve(get(rel), "val/CER")
        axs[0].plot(x, ema(yt), color=c, label=lab)
        axs[1].plot(x, ema(yv - yt), color=c, label=lab)
    axs[0].set_ylim(0, 30); axs[0].set_title("Train CER"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("train CER (%), EMA")
    axs[0].legend(fontsize=8)
    axs[1].axhline(0, color=INK2, lw=0.8); axs[1].set_ylim(-5, 25)
    axs[1].set_title("Generalization gap: val − train CER"); axs[1].set_xlabel("epoch"); axs[1].set_ylabel("CER gap (pts), EMA")
    val_cer_panel(axs[2], runs, allc, "Val CER (zoomed)", ylim=(14, 26))
    bar_panel(axs[3], ["0"] + [str(e) for e in NS], [test_metric(get(r)) for r in runs.values()], allc,
              "Test CER vs smoothing ε", ylim=(17, 24))
    baseline_band(axs[3]); axs[3].set_xlabel("neighbour smoothing ε")
    fig.suptitle("Sweep 5 · keyboard-neighbour label smoothing (AdamW wd 0.3, dropout 0.2, no aux loss)",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "08_neighbor_smoothing.png")


def fig_weight_decay():
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.3), gridspec_kw={"width_ratios": [1.1, 1.1, 1.1, 1]})
    cols = ramp(5)
    runs = {"Adam, wd=0 (dropout 0.2)": DO[0.2], **{f"AdamW wd={w}": r for w, r in WD.items()}}
    allc = [BASE] + cols
    for (lab, rel), c in zip(runs.items(), allc):
        x, yt = curve(get(rel), "train/CER"); _, yv = curve(get(rel), "val/CER")
        axs[0].plot(x, ema(yt), color=c, label=lab)
        axs[1].plot(x, ema(yv - yt), color=c, label=lab)
    axs[0].set_ylim(0, 30); axs[0].set_title("Train CER"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("train CER (%), EMA")
    axs[0].legend(fontsize=8)
    axs[1].axhline(0, color=INK2, lw=0.8); axs[1].set_ylim(-5, 25)
    axs[1].set_title("Generalization gap: val − train CER"); axs[1].set_xlabel("epoch"); axs[1].set_ylabel("CER gap (pts), EMA")
    val_cer_panel(axs[2], runs, allc, "Val CER (zoomed)", ylim=(15, 30))
    labels = ["0", "0\nrep"] + [str(w) for w in WD]
    vals = [test_metric(get(DO[0.2])), test_metric(get(DO_EXTRA_02))] + [test_metric(get(r)) for r in WD.values()]
    bar_panel(axs[3], labels, vals, [BASE, "#b5b4ae"] + cols, "Test CER vs weight decay", ylim=(18, 24))
    baseline_band(axs[3]); axs[3].set_xlabel("weight decay")
    fig.suptitle("Sweep 4 · AdamW weight decay (dropout 0.2, kw32, no aux loss)", x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "07_weight_decay.png")
    for lab, rel in runs.items():
        x, yt = curve(get(rel), "train/CER"); _, yv = curve(get(rel), "val/CER")
        print(f"{lab:<28} final train {yt[-5:].mean():5.2f}  val {yv[-5:].mean():5.2f}  gap {np.mean(yv[-5:] - yt[-5:]):5.2f}")


def fig_val_vs_test():
    """Is val CER a good proxy for test CER? (checkpoint selection uses val/CER)."""
    pts = []
    for tag, d, c in [("kw", KW, CAT[0]), ("kw pad", KW_PADDED, CAT[0]), ("wu", WU, CAT[2]),
                      ("p", DO, CAT[3]), ("aux", AUX, CAT[1])]:
        for k, rel in d.items():
            run = get(rel)
            if test_metric(run) < 60:
                pts.append((val_best(run), test_metric(run), f"{tag} {k}".replace("finger+hand aux, ", ""), c))
    for tr, ev in BASELINES.items():
        r = get(ev) if ev else get(tr)
        pts.append((val_best(r), test_metric(r), "", BASE))
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for v, t, lab, c in pts:
        ax.scatter(v, t, s=50, color=c, edgecolor=SURFACE, linewidth=2, zorder=3)
        if lab and (v > 22 or t < 20 or t > 25):
            ax.annotate(lab, (v, t), xytext=(5, 3), textcoords="offset points", fontsize=8, color=INK2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
                       [("baseline repeats", BASE), ("kernel width", CAT[0]), ("warmup", CAT[2]),
                        ("dropout", CAT[3]), ("finger aux", CAT[1])]], fontsize=8, loc="lower right")
    lim = (15, 55)
    ax.plot(lim, lim, color=GRID, lw=1, zorder=1)
    ax.set_xlim(*lim); ax.set_ylim(15, 40)
    ax.set_xlabel("best val CER (%)  — used for checkpoint selection"); ax.set_ylabel("test CER (%)")
    ax.set_title("Val CER vs test CER per run")
    fig.tight_layout()
    save(fig, "05_val_vs_test.png")


if __name__ == "__main__":
    fig_overview()
    fig_kernel_width()
    fig_warmup()
    fig_dropout()
    fig_aux()
    fig_val_vs_test()
    fig_weight_decay()
    fig_neighbor_smoothing()
