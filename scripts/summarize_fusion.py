"""Summarize a decode-time fusion sweep (train=False multirun).

Usage (from repo root):
    python scripts/summarize_fusion.py logs/<date>/<time> [more multirun dirs ...]

Prints a table sorted by val CER and writes figures/06_fusion_<time>.png with
val/test CER heatmaps over (finger_fusion_weight, hand_fusion_weight).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def collect(sweep_dirs):
    rows = []
    for d in sweep_dirs:
        for res in sorted(Path(d).glob("job*/results.json")):
            job = res.parent
            cfg = yaml.safe_load((job / "hydra_configs" / "config.yaml").read_text())
            m, r = cfg["module"], json.loads(res.read_text())
            rows.append({
                "ckpt": Path(cfg["checkpoint"]).parts[-3] if cfg.get("checkpoint") else "?",
                "a": float(m.get("finger_fusion_weight", 0.0)),
                "b": float(m.get("hand_fusion_weight", 0.0)),
                "blank": bool(m.get("fuse_blank", False)),
                **{k.split("/")[1]: v for k, v in r["val_metrics"][0].items()},
                **{"test_" + k.split("/")[1]: v for k, v in r["test_metrics"][0].items()},
            })
    return rows


def main():
    dirs = sys.argv[1:]
    rows = collect(dirs)
    if not rows:
        sys.exit("no results.json found")
    rows.sort(key=lambda r: (r["ckpt"], r["CER"]))
    hdr = f"{'checkpoint':<10} {'a':>5} {'b':>5} {'blank':>5} | {'val CER':>7} | {'test CER':>8} {'IER':>5} {'DER':>5} {'SER':>5}"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['ckpt']:<10} {r['a']:>5.2f} {r['b']:>5.2f} {str(r['blank']):>5} | {r['CER']:>7.2f} | "
              f"{r['test_CER']:>8.2f} {r['test_IER']:>5.2f} {r['test_DER']:>5.2f} {r['test_SER']:>5.2f}")

    for ck in sorted({r["ckpt"] for r in rows}):
        sub = [r for r in rows if r["ckpt"] == ck]
        base = next((r for r in sub if r["a"] == 0 and r["b"] == 0), None)
        best = min(sub, key=lambda r: r["CER"])
        if base:
            print(f"\n[{ck}] no fusion: val {base['CER']:.2f} / test {base['test_CER']:.2f}   "
                  f"best-by-val (a={best['a']}, b={best['b']}, blank={best['blank']}): "
                  f"val {best['CER']:.2f} / test {best['test_CER']:.2f}  "
                  f"(delta test {best['test_CER'] - base['test_CER']:+.2f})")

    # heatmaps (fuse_blank=False only)
    sub = [r for r in rows if not r["blank"]]
    A, B = sorted({r["a"] for r in sub}), sorted({r["b"] for r in sub})
    if len(A) > 1 and len(B) >= 1:
        cks = sorted({r["ckpt"] for r in sub})
        fig, axs = plt.subplots(len(cks), 2, figsize=(9, 3.6 * len(cks)), squeeze=False)
        for i, ck in enumerate(cks):
            for j, key in enumerate(["CER", "test_CER"]):
                M = np.full((len(B), len(A)), np.nan)
                for r in sub:
                    if r["ckpt"] == ck:
                        M[B.index(r["b"]), A.index(r["a"])] = r[key]
                ax = axs[i, j]
                im = ax.imshow(M, cmap="Blues_r", aspect="auto", origin="lower")
                for (y, x), v in np.ndenumerate(M):
                    if not np.isnan(v):
                        ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=8,
                                color="white" if v < np.nanmean(M) else "black")
                ax.set_xticks(range(len(A)), A); ax.set_yticks(range(len(B)), B)
                ax.set_xlabel("finger fusion weight α"); ax.set_ylabel("hand fusion weight β")
                ax.set_title(f"{ck} · {'val' if key == 'CER' else 'test'} CER (%)", loc="left")
                fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        out = ROOT / "figures" / f"06_fusion_{Path(dirs[0]).name}.png"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        print("\nwrote", out)


if __name__ == "__main__":
    main()
