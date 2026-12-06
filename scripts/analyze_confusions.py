"""Are the model's substitution errors within-finger / within-hand?

Usage (repo root):
    python scripts/analyze_confusions.py <checkpoint.ckpt> [--split test|val]

Runs greedy decoding on the chosen split, aligns predictions to targets with
Levenshtein editops, and compares how often a substituted character shares the
target's finger / hand against a chance baseline (predicted char drawn from the
marginal distribution of substitution outputs).
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import Levenshtein
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from emg2qwerty import transforms  # noqa: F401
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.lightning import FINGER, TDSConvCTCModule

ROOT = Path(__file__).resolve().parents[1]
HAND = lambda f: None if f is None else ("L" if f <= 3 else "R" if f <= 7 else "thumb")  # noqa: E731
ROWS = ["1234567890-=", "qwertyuiop[]", "asdfghjkl;'", "zxcvbnm,./"]
POS = {c: (r, i) for r, row in enumerate(ROWS) for i, c in enumerate(row)}


def finger(c: str):
    return FINGER.get(c.lower())


def adjacent(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    if a not in POS or b not in POS:
        return False
    (r1, c1), (r2, c2) = POS[a], POS[b]
    return abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1 and (a != b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    with initialize_config_dir(str(ROOT / "config"), version_base=None):
        cfg = compose("base", overrides=["user=single_user"])
    sessions = [ROOT / "data" / f"{s['session']}.hdf5" for s in cfg.dataset[args.split]]
    tf = transforms.Compose([instantiate(t) for t in cfg.transforms[args.split]])

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    module = TDSConvCTCModule.load_from_checkpoint(
        args.checkpoint, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler, decoder=cfg.decoder,
        map_location=dev, strict=False,  # older no-aux checkpoints lack the finger/hand heads
    ).eval().to(dev)

    subs, ins, dels, n_ref = [], [], [], 0
    ins_dup = 0
    for path in sessions:
        ds = WindowedEMGDataset(path, transform=tf, window_length=None, padding=(0, 0), jitter=False)
        for i in range(len(ds)):
            x, y = ds[i]
            with torch.no_grad():
                em = module(x.unsqueeze(1).to(dev))  # (T, 1, C)
            module.decoder.reset() if hasattr(module.decoder, "reset") else None
            pred = module.decoder.decode_batch(em.cpu().numpy(), np.array([em.shape[0]]))[0].text
            ref = LabelData.from_labels(y.numpy()).text
            n_ref += len(ref)
            for op, pi, ri in Levenshtein.editops(pred, ref):
                if op == "replace":
                    subs.append((ref[ri], pred[pi]))
                elif op == "delete":  # char in pred not in ref -> insertion error
                    ins.append(pred[pi])
                    if (pi > 0 and pred[pi - 1] == pred[pi]) or (pi + 1 < len(pred) and pred[pi + 1] == pred[pi]):
                        ins_dup += 1
                else:
                    dels.append(ref[ri])

    print(f"{args.split}: {n_ref} ref chars | subs {len(subs)} ({100*len(subs)/n_ref:.1f}%) "
          f"ins {len(ins)} ({100*len(ins)/n_ref:.1f}%) dels {len(dels)} ({100*len(dels)/n_ref:.1f}%)")
    print(f"insertions that duplicate a neighbouring predicted char: {ins_dup}/{len(ins)}")

    mapped = [(t, p) for t, p in subs if finger(t) is not None and finger(p) is not None]
    pred_marg = Counter(p for _, p in mapped)
    tot = sum(pred_marg.values())

    def rates(rel):
        obs = sum(rel(t, p) for t, p in mapped) / len(mapped)
        # chance: predicted char ~ marginal of substitution outputs, excluding the target itself
        exp = 0.0
        for t, _ in mapped:
            z = tot - pred_marg[t]
            exp += sum(n for c, n in pred_marg.items() if c != t and rel(t, c)) / max(z, 1)
        return obs, exp / len(mapped)

    print(f"\nsubstitutions with both chars on the finger map: {len(mapped)}/{len(subs)}")
    for name, rel in [("same finger", lambda a, b: finger(a) == finger(b)),
                      ("same hand", lambda a, b: HAND(finger(a)) == HAND(finger(b))),
                      ("adjacent key", adjacent),
                      ("same finger AND adjacent", lambda a, b: finger(a) == finger(b) and adjacent(a, b))]:
        o, e = rates(rel)
        print(f"  {name:<26} observed {100*o:5.1f}%   chance {100*e:5.1f}%")

    print("\nTop 20 substitutions (target -> predicted):")
    for (t, p), n in Counter(subs).most_common(20):
        tag = "same-finger" if finger(t) is not None and finger(t) == finger(p) else (
            "same-hand" if finger(t) is not None and finger(p) is not None and HAND(finger(t)) == HAND(finger(p)) else "")
        print(f"  {t!r:>6} -> {p!r:<6} {n:4d}  {tag}")


if __name__ == "__main__":
    main()
