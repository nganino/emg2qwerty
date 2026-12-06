"""Report figures: what worked (regularisation + neighbour smoothing, greedy vs beam+LM)
and the finger-prior architecture variants that did not.

Run from the repo root (PYTHONPATH=.):  python scripts/plot_report.py
Needs beam_results.json / emissions_test.npz next to each checkpoint (scripts/eval_beam.py);
missing beam results are drawn as greedy-only.

  R1_stage_ladder.png        test CER per stage, greedy vs beam+LM
  R2_error_breakdown.png     IER / DER / SER per stage and decoder
  R3_training_curves.png     train CER, val CER, generalisation gap per stage
  R4_substitution_types.png  what kind of substitutions remain (greedy, test)
  B1_finger_variants.png     finger-prior variants vs their matched reference, both decoders
  B2_neighbour_sets.png      physical vs same-finger smoothing targets on the keyboard
  B3_hand_split.png          hand-split encoder: where the extra errors come from
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import Levenshtein
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from emg2qwerty.data import LabelData
from emg2qwerty.lightning import _KEY_ROWS, FINGER
from plot_sweeps import (BASE, BLUE_RAMP, CAT, DO, GRID, INK, INK2, LOGS, MUTED, NS, SURFACE, WD, curve,
                         ema, get, save)

BLANK = 98

# ---------------------------------------------------------------- runs
STAGES = {  # name -> run dir (relative to logs/)
    "Stock baseline": "2026-11-22/18-15-09",
    "+ dropout 0.2": DO[0.2],
    "+ AdamW wd 0.3": WD[0.3],
    "+ neighbour\nsmoothing ε=0.2": NS[0.2],
}
STAGE_COLORS = [BASE, BLUE_RAMP[1], BLUE_RAMP[3], BLUE_RAMP[5]]
FINGER_SMOOTH = ("2026-12-03/07-58-54/job0_module.aux_loss_weight=0,module.neighbor_smoothing=0.2,"
                 "module.neighbor_type=finger,optimizer.weight_decay=0.3,optimizer=adamw")
FACT = {r: f"2026-12-02/21-29-03/job{i}_module.aux_loss_weight=0,module.output_head=factorized,"
           f"module.residual_scale={r},optimizer.weight_decay=0.3,optimizer=adamw"
        for i, r in enumerate(["0", "0.1", "1.0"])}
FACT_LEARNED = ("2026-12-02/23-27-06/job0_module.aux_loss_weight=0,module.learn_finger_map=True,"
                "module.output_head=factorized,module.residual_scale=0.1,optimizer.weight_decay=0.3,optimizer=adamw")
HAND_SPLIT = ("2026-12-03/09-00-29/job0_module.aux_loss_weight=0,module.encoder=hand_split,"
              "module.mlp_features=[528],module.neighbor_smoothing=0.2,optimizer.weight_decay=0.3,optimizer=adamw")
AUX08 = "2026-12-01/11-56-52"

GREEDY_C, BEAM_C = CAT[0], CAT[1]  # decoder identity, used in every figure


# ---------------------------------------------------------------- results
def ckpt_dir(rel: str) -> Path:
    return LOGS / rel / "checkpoints"


def decoded(rel: str) -> dict:
    """{'greedy': {CER, IER, DER, SER}, 'beam': {...} or None, 'beam_cfg': (w, b)} on test.
    Beam = the (lm_weight, bonus) with the lowest val CER, applied to test."""
    f = ckpt_dir(rel) / "beam_results.json"
    if not f.exists():
        r = json.loads((LOGS / rel / "results.json").read_text())["test_metrics"][0]
        return {"greedy": {k: r[f"test/{k}"] for k in ("CER", "IER", "DER", "SER")}, "beam": None}
    res = json.loads(f.read_text())
    test = {(r["kind"], r["lm_weight"], r["insertion_bonus"]): r for r in res if r["split"] == "test"}
    best = min((r for r in res if r["split"] == "val" and r["kind"] == "beam"), key=lambda r: r["CER"])
    return {"greedy": test[("greedy", 0.0, 0.0)],
            "beam": test[("beam", best["lm_weight"], best["insertion_bonus"])],
            "beam_cfg": (best["lm_weight"], best["insertion_bonus"])}


# ---------------------------------------------------------------- confusions
POS = {}
for plain, shifted, x0, row in _KEY_ROWS:
    for i, (p, s) in enumerate(zip(plain, shifted)):
        POS[p] = POS[s] = (x0 + i, row)


def finger(c):
    return FINGER.get(c.lower())


def hand(c):
    f = finger(c)
    return None if f is None or f == 8 else ("L" if f <= 3 else "R")


def sub_category(t: str, p: str) -> str:
    if t not in POS or p not in POS:
        return "space / enter / backspace"
    (x1, r1), (x2, r2) = POS[t], POS[p]
    if ((x1 - x2) ** 2 + (r1 - r2) ** 2) ** 0.5 <= 1.3:
        return "adjacent key"
    if hand(t) and hand(t) == hand(p):
        return "same hand, not adjacent"
    return "other hand"


SUB_CATS = ["adjacent key", "same hand, not adjacent", "other hand", "space / enter / backspace"]
SUB_COLORS = [BLUE_RAMP[4], BLUE_RAMP[2], CAT[1], "#b5b4ae"]


def greedy_text(em: np.ndarray) -> str:
    a = em.argmax(-1)
    keep = np.r_[True, a[1:] != a[:-1]] & (a != BLANK)
    return LabelData.from_labels(a[keep]).text


def substitutions(rel: str, split: str = "test"):
    """Greedy-decoded substitution pairs (target, predicted) and #reference chars."""
    f = ckpt_dir(rel) / f"emissions_{split}.npz"
    if not f.exists():
        return None
    data = np.load(f)
    subs, n_ref = [], 0
    for key in sorted(k for k in data.files if k.startswith("em_")):
        pred, ref = greedy_text(data[key]), LabelData.from_labels(data["y_" + key[3:]]).text
        n_ref += len(ref)
        subs += [(ref[ri], pred[pi]) for op, pi, ri in Levenshtein.editops(pred, ref) if op == "replace"]
    return subs, n_ref


# ---------------------------------------------------------------- helpers
def paired_bars(ax, x, greedy, beam, w=0.36, cg=GREEDY_C, cb=BEAM_C, label=True, fs=8):
    ax.bar(x - w / 2, greedy, w, color=cg, edgecolor=SURFACE, linewidth=2,
           label="greedy CTC" if label else None)
    b = [np.nan if v is None else v for v in beam]
    ax.bar(x + w / 2, b, w, color=cb, edgecolor=SURFACE, linewidth=2,
           label="beam search + 6-gram char LM" if label else None)
    for xi, g, bv in zip(x, greedy, beam):
        ax.text(xi - w / 2, g + 0.25, f"{g:.1f}", ha="center", va="bottom", fontsize=fs, color=INK2)
        if bv is None:
            ax.text(xi + w / 2, 0.6, "n/a", ha="center", va="bottom", fontsize=fs - 1, color=MUTED)
        else:
            ax.text(xi + w / 2, bv + 0.25, f"{bv:.1f}", ha="center", va="bottom", fontsize=fs, color=INK2)


# ---------------------------------------------------------------- figures
def fig_stage_ladder():
    d = {k: decoded(r) for k, r in STAGES.items()}
    g = np.array([v["greedy"]["CER"] for v in d.values()])
    b = np.array([v["beam"]["CER"] for v in d.values()])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(d))
    paired_bars(ax, x, g, b, fs=9)
    for xi, gi, bi in zip(x, g, b):
        ax.annotate("", xy=(xi + 0.18, bi + 1.6), xytext=(xi - 0.18, gi + 1.6),
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=1, connectionstyle="arc3,rad=-0.25"))
        ax.text(xi, gi + 2.6, f"LM −{100 * (1 - bi / gi):.0f}%", ha="center", fontsize=8.5, color=INK)
    ax.plot(x - 0.18, g, color=GREEDY_C, lw=1, ls=":", zorder=0)
    ax.plot(x + 0.18, b, color=BEAM_C, lw=1, ls=":", zorder=0)
    ax.set_xticks(x, list(d))
    ax.set_ylim(0, 27)
    ax.set_ylabel("test CER (%)  (lower is better)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"Each change is cumulative: test CER {g[0]:.1f} → {b[-1]:.1f} "
                 f"({100 * (1 - b[-1] / g[0]):.0f}% fewer errors)")
    cfgs = ", ".join(f"{w:g}/{bb:g}" for w, bb in (v["beam_cfg"] for v in d.values()))
    fig.text(0.01, -0.02, f"Beam 50, LM weight / insertion bonus chosen on val per model ({cfgs}). "
             "Single training run per stage.", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "R1_stage_ladder.png")
    return d


def fig_error_breakdown(d):
    comps = [("SER", "substitutions (wrong key)"), ("IER", "missed characters"), ("DER", "extra characters")]
    colors = [BLUE_RAMP[4], BLUE_RAMP[2], BLUE_RAMP[0]]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, kind, title in zip(axs, ["greedy", "beam"], ["Greedy CTC", "Beam search + char LM"]):
        x = np.arange(len(d))
        bottom = np.zeros(len(d))
        for (k, lab), c in zip(comps, colors):
            v = np.array([r[kind][k] for r in d.values()])
            ax.bar(x, v, 0.6, bottom=bottom, color=c, edgecolor=SURFACE, linewidth=2, label=lab)
            for xi, vi, bi in zip(x, v, bottom):
                if vi > 1.2:
                    ax.text(xi, bi + vi / 2, f"{vi:.1f}", ha="center", va="center", fontsize=8,
                            color=SURFACE if c != BLUE_RAMP[0] else INK)
            bottom += v
        for xi, t in zip(x, bottom):
            ax.text(xi, t + 0.3, f"{t:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(x, list(d), fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("test error (% of reference characters)")
    axs[1].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Regularisation mainly cuts missed characters under greedy decoding, but makes substitutions fixable by the LM "
                 "(beam SER 9.8 → 6.7 while greedy SER barely moves)",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "R2_error_breakdown.png")


def fig_training_curves():
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    for (lab, rel), c in zip(STAGES.items(), STAGE_COLORS):
        lab = lab.replace("\n", " ")
        x, yt = curve(get(rel), "train/CER")
        _, yv = curve(get(rel), "val/CER")
        axs[0].plot(x, ema(yt), color=c, label=lab)
        axs[1].plot(x, ema(yv), color=c, label=lab)
        axs[2].plot(x, ema(yv - yt), color=c, label=lab)
        axs[2].text(x[-1] + 2, ema(yv - yt)[-1], f"{np.mean(yv[-5:] - yt[-5:]):.1f}", fontsize=8,
                    color=INK2, va="center")
    axs[0].set_ylim(0, 40); axs[0].set_title("Train CER (how well it fits)")
    axs[1].set_ylim(14, 40); axs[1].set_title("Val CER (greedy)")
    axs[2].set_ylim(-5, 25); axs[2].axhline(0, color=INK2, lw=0.8)
    axs[2].set_title("Generalisation gap: val − train CER"); axs[2].set_xlim(right=158)
    for ax, yl in zip(axs, ["train CER (%)", "val CER (%)", "gap (CER points)"]):
        ax.set_xlabel("epoch"); ax.set_ylabel(yl + ", EMA-smoothed")
    axs[0].legend(fontsize=8.5)
    fig.suptitle("Why it works: each regulariser trades a little training fit for a smaller train/val gap",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "R3_training_curves.png")


def sub_stack(ax, runs: dict, title: str):
    x = np.arange(len(runs))
    bottom = np.zeros(len(runs))
    data = {lab: substitutions(rel) for lab, rel in runs.items()}
    for cat, c in zip(SUB_CATS, SUB_COLORS):
        v = np.array([100 * sum(sub_category(t, p) == cat for t, p in s) / n if s else np.nan
                      for s, n in (data[l] or ([], 1) for l in runs)])
        ax.bar(x, v, 0.6, bottom=bottom, color=c, edgecolor=SURFACE, linewidth=2, label=cat)
        bottom += np.nan_to_num(v)
    for xi, lab in zip(x, runs):
        s = data[lab]
        if s:
            adj = 100 * sum(sub_category(t, p) == "adjacent key" for t, p in s[0]) / len(s[0])
            ax.text(xi, bottom[xi] + 0.15, f"{bottom[xi]:.1f}%\n{adj:.0f}% adjacent", ha="center",
                    va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, list(runs), fontsize=8.5)
    ax.set_ylabel("substitutions (% of reference chars)")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    return data


def top_pairs(ax, data: dict, colors, n=12, title=""):
    first = next(iter(data.values()))[0]
    pairs = [p for p, _ in Counter(first).most_common(n)]
    labs = list(data)
    w = 0.8 / len(labs)
    y = np.arange(len(pairs))
    for i, (lab, c) in enumerate(zip(labs, colors)):
        cnt = Counter(data[lab][0])
        ax.barh(y + (i - (len(labs) - 1) / 2) * w, [cnt[p] for p in pairs], w, color=c,
                edgecolor=SURFACE, linewidth=1, label=lab.replace("\n", " "))
    ax.set_yticks(y, [f"{t!r} → {p!r}" for t, p in pairs], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("count (test, greedy)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="lower right")


def fig_substitution_types():
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    data = sub_stack(axs[0], STAGES, "Substitution errors by type")
    axs[0].set_ylim(0, 19)
    axs[0].legend(fontsize=8, loc="upper center", ncol=2)
    top_pairs(axs[1], {"+ AdamW wd 0.3": data["+ AdamW wd 0.3"],
                       "+ neighbour smoothing": data["+ neighbour\nsmoothing ε=0.2"]},
              [STAGE_COLORS[2], STAGE_COLORS[3]], title="Most frequent substitutions before / after smoothing")
    fig.suptitle("Most remaining substitutions are adjacent keys; neighbour smoothing cuts the worst pairs "
                 "(s→e 31→17, c→f 21→9) (greedy decoding, test)", x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "R4_substitution_types.png")


def fig_finger_variants():
    groups = [
        ("Auxiliary finger + hand\nCTC heads", [("reference:\ndropout 0.2", DO[0.2], True),
                                                ("+ aux heads\nλ=0.8", AUX08, False)]),
        ("Factorised output head\n(finger × row × reach × shift)",
         [("reference:\nAdamW wd 0.3", WD[0.3], True), ("factorised\nresidual 0", FACT["0"], False),
          ("factorised\nresidual 1.0", FACT["1.0"], False), ("learned\nfinger map", FACT_LEARNED, False)]),
        ("Which keys get the\nsmoothing mass", [("physical\nneighbours (ref)", NS[0.2], True),
                                                ("same-finger\nkeys", FINGER_SMOOTH, False)]),
        ("Encoder", [("shared encoder\n+ smoothing (ref)", NS[0.2], True),
                     ("hand-split\nencoder", HAND_SPLIT, False)]),
    ]
    fig, ax = plt.subplots(figsize=(15, 5.2))
    x0, ticks, labels = 0.0, [], []
    for gi, (gname, runs) in enumerate(groups):
        xs = []
        for lab, rel, is_ref in runs:
            d = decoded(rel)
            g = d["greedy"]["CER"]
            b = None if d["beam"] is None else d["beam"]["CER"]
            paired_bars(ax, np.array([x0]), [g], [b], w=0.34, label=(gi == 0 and not is_ref),
                        cg=GREEDY_C if not is_ref else "#a9a8a3", cb=BEAM_C if not is_ref else "#6f6e6a")
            ticks.append(x0); labels.append(lab); xs.append(x0)
            x0 += 1
        ax.text(np.mean(xs), 28.6, gname, ha="center", va="top", fontsize=9.5, color=INK)
        if gi < len(groups) - 1:
            ax.axvline(x0 - 0.1, color=GRID, lw=1)
        x0 += 0.8
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREEDY_C, label="variant · greedy"), Patch(color=BEAM_C, label="variant · beam + LM"),
                       Patch(color="#a9a8a3", label="matched reference · greedy"),
                       Patch(color="#6f6e6a", label="matched reference · beam + LM")],
              fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.set_ylim(0, 29)
    ax.set_ylabel("test CER (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Finger-prior variants vs. their matched reference: within ~0.5 CER of it, except the hand-split "
                 "encoder and same-finger smoothing, which are clearly worse", pad=8)
    fig.tight_layout()
    save(fig, "B1_finger_variants.png")


def draw_keyboard(ax, target: str, weights: dict[str, float], title: str, color: str):
    for plain, _, x0, row in _KEY_ROWS:
        for i, ch in enumerate(plain):
            x, y = x0 + i, -row
            w = weights.get(ch, 0.0)
            if ch == target:
                fc, tc = INK, SURFACE
            elif w > 0:
                fc, tc = color, SURFACE
            else:
                fc, tc = "#f0efec", INK2
            ax.add_patch(FancyBboxPatch((x - 0.44, y - 0.42), 0.88, 0.84, boxstyle="round,pad=0,rounding_size=0.12",
                                        fc=fc, ec=SURFACE, lw=1.5))
            ax.text(x, y, ch, ha="center", va="center", fontsize=9, color=tc, family="monospace")
            fi = FINGER.get(ch)
            if fi is not None and fi == FINGER.get(target) and ch != target and w == 0:
                ax.add_patch(FancyBboxPatch((x - 0.44, y - 0.42), 0.88, 0.84,
                                            boxstyle="round,pad=0,rounding_size=0.12", fc="none", ec=color,
                                            lw=1.2, ls="--"))
    ax.set_xlim(-0.2, 15); ax.set_ylim(-3.7, 0.7); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=10)


def fig_neighbour_sets():
    from emg2qwerty.charset import charset
    from emg2qwerty.lightning import finger_neighbor_matrix, keyboard_neighbor_matrix
    cs = charset()
    mats = {"physical": keyboard_neighbor_matrix(1.3), "finger": finger_neighbor_matrix()}
    lab2ch = {i: LabelData.from_labels([i]).text for i in range(cs.num_classes) if i != cs.null_class}
    ch2lab = {c: i for i, c in lab2ch.items()}
    fig, axs = plt.subplots(2, 2, figsize=(14, 5.4))
    for r, target in enumerate(["r", "k"]):
        for c, (kind, col, name) in enumerate([("physical", BLUE_RAMP[3], "physical neighbours (radius 1.3 keys)"),
                                               ("finger", CAT[1], "same-finger keys")]):
            row = mats[kind][ch2lab[target]]
            wts = {lab2ch[j]: float(v) for j, v in enumerate(row) if v > 0}
            draw_keyboard(axs[r, c], target, wts, f"'{target}' → {name}: {len(wts)} keys, "
                          f"ε/{len(wts)} = {0.2 / len(wts):.3f} each", col)
    fig.suptitle("Where the ε = 0.2 smoothing mass goes for a target key. Physical neighbours are the keys an EMG "
                 "decoder actually confuses; same-finger keys include far reaches (r → b, v, g).  Dashed = same finger, not a neighbour",
                 x=0.01, ha="left", fontsize=10.5, color=INK2)
    fig.tight_layout()
    save(fig, "B2_neighbour_sets.png")


def fig_hand_split():
    runs = {"shared encoder\n+ smoothing": NS[0.2], "hand-split encoder\n+ smoothing": HAND_SPLIT}
    if substitutions(HAND_SPLIT) is None:
        print("skip B3: no emissions for the hand-split model yet")
        return
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [0.8, 1.2]})
    data = sub_stack(axs[0], runs, "Substitutions by type")
    axs[0].legend(fontsize=8, loc="upper left")
    hs = {k: v for k, v in data.items()}
    # order pairs by the hand-split model's counts: that is where the extra errors are
    hs = {"hand-split encoder\n+ smoothing": data["hand-split encoder\n+ smoothing"],
          "shared encoder\n+ smoothing": data["shared encoder\n+ smoothing"]}
    top_pairs(axs[1], hs, [CAT[0], BASE], n=12, title="Most frequent substitutions (hand-split model's top 12)")
    fig.suptitle("Splitting the encoder by hand doubles same-hand confusions (t ↔ r, l → o): "
                 "each path loses the other hand's context", x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "B3_hand_split.png")


if __name__ == "__main__":
    d = fig_stage_ladder()
    fig_error_breakdown(d)
    fig_training_curves()
    fig_substitution_types()
    fig_finger_variants()
    fig_neighbour_sets()
    fig_hand_split()
