"""Greedy vs. beam-search + 6-gram char LM decoding for trained checkpoints.

Usage (repo root, PYTHONPATH=.):
    python scripts/eval_beam.py <ckpt> [<ckpt> ...] --splits val test \
        --lm-weights 0 1 2 3 --bonuses 0 1 2 3 --workers 24

1. Runs each checkpoint once over full sessions (no windowing, as in test) and caches
   the per-session log-prob emissions next to the checkpoint (emissions_<split>.npz).
2. Decodes the cached emissions with the greedy decoder and with CTCBeamDecoder for
   every (lm_weight, insertion_bonus) pair, in parallel worker processes.
3. Prints CER (and IER/DER/SER) per configuration and writes beam_results.json next to
   each checkpoint. Pick the LM settings on val, report them on test.

Uses real kenlm if installed, otherwise emg2qwerty/arpa_lm.py (same scores, pure Python).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LM_PATH = ROOT / "models" / "lm" / "wikitext-103-6gram-charlm.bin"


def compute_emissions(ckpt: Path, split: str) -> Path:
    out = ckpt.parent / f"emissions_{split}.npz"
    if out.exists():
        return out
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    from emg2qwerty import transforms
    from emg2qwerty.data import WindowedEMGDataset
    from emg2qwerty.lightning import TDSConvCTCModule

    with initialize_config_dir(str(ROOT / "config"), version_base=None):
        cfg = compose("base", overrides=["user=single_user"])
    tf = transforms.Compose([instantiate(t) for t in cfg.transforms[split]])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    module = TDSConvCTCModule.load_from_checkpoint(
        str(ckpt), optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler, decoder=cfg.decoder,
        map_location=dev, strict=False,
    ).eval().to(dev)
    # strict=False is only to tolerate the (unused) finger/hand aux heads missing from older
    # checkpoints; anything else missing or unexpected means a silently random layer.
    raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    module.on_load_checkpoint(raw)
    missing, unexpected = module.load_state_dict(raw["state_dict"], strict=False)
    derived = ("finger_head", "hand_head", "finger_of", "hand_of_finger")  # unused / rebuilt in __init__
    bad = [k for k in missing if not k.startswith(derived)] + list(unexpected)
    if bad:
        raise RuntimeError(f"{ckpt}: checkpoint does not match the model: {bad[:8]}")
    module.to(dev)
    arrays = {}
    for k, s in enumerate(cfg.dataset[split]):
        ds = WindowedEMGDataset(ROOT / "data" / f"{s['session']}.hdf5", transform=tf,
                                window_length=None, padding=(0, 0), jitter=False)
        for i in range(len(ds)):
            x, y = ds[i]
            with torch.no_grad():
                em = module(x.unsqueeze(1).to(dev))[:, 0].float().cpu().numpy()  # (T, C) log-probs
            arrays[f"em_{k}_{i}"] = em
            arrays[f"y_{k}_{i}"] = y.numpy()
    np.savez_compressed(out, **arrays)
    return out


def decode_job(args: tuple[str, str, str, float, float, int]) -> dict:
    npz, split, kind, lm_weight, bonus, beam = args
    from emg2qwerty.data import LabelData
    from emg2qwerty.decoder import CTCBeamDecoder, CTCGreedyDecoder
    from emg2qwerty.metrics import CharacterErrorRates

    data = np.load(npz)
    if kind == "greedy":
        dec = CTCGreedyDecoder()
    else:
        dec = CTCBeamDecoder(beam_size=beam, max_labels_per_timestep=10, lm_path=str(LM_PATH),
                             lm_weight=lm_weight, insertion_bonus=bonus)
    metric = CharacterErrorRates()
    t0 = time.time()
    for key in sorted(k for k in data.files if k.startswith("em_")):
        em = data[key]
        pred = dec.decode_batch(em[:, None], np.array([len(em)]))[0]
        metric.update(prediction=pred, target=LabelData.from_labels(data["y_" + key[3:]]))
    res = {k.split("/")[-1]: float(v) for k, v in metric.compute().items()}
    return dict(split=split, kind=kind, lm_weight=lm_weight, insertion_bonus=bonus, beam=beam,
                seconds=round(time.time() - t0, 1), **res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--lm-weights", nargs="+", type=float, default=[1.0, 2.0, 3.0])
    ap.add_argument("--bonuses", nargs="+", type=float, default=[1.0, 2.0, 3.0])
    ap.add_argument("--beam", type=int, default=50)
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    args = ap.parse_args()

    for ckpt in map(Path, args.checkpoints):
        print(f"\n=== {ckpt}")
        jobs = []
        for split in args.splits:
            npz = str(compute_emissions(ckpt, split))
            jobs.append((npz, split, "greedy", 0.0, 0.0, 1))
            jobs += [(npz, split, "beam", w, b, args.beam)
                     for w, b in itertools.product(args.lm_weights, args.bonuses)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(decode_job, jobs))
        for r in results:
            print(f"  {r['split']:<4} {r['kind']:<6} lm_w {r['lm_weight']:3.1f} bonus {r['insertion_bonus']:3.1f}  "
                  f"CER {r['CER']:6.2f}  IER {r['IER']:5.2f}  DER {r['DER']:5.2f}  SER {r['SER']:5.2f}  "
                  f"({r['seconds']:.0f}s)")
        if "val" in args.splits and "test" in args.splits:
            beams_val = [r for r in results if r["split"] == "val" and r["kind"] == "beam"]
            best = min(beams_val, key=lambda r: r["CER"])
            test = {(r["kind"], r["lm_weight"], r["insertion_bonus"]): r for r in results if r["split"] == "test"}
            g = test[("greedy", 0.0, 0.0)]
            b = test[("beam", best["lm_weight"], best["insertion_bonus"])]
            print(f"  -> best on val: lm_weight {best['lm_weight']}, bonus {best['insertion_bonus']} | "
                  f"test CER greedy {g['CER']:.2f} -> beam+LM {b['CER']:.2f}")
        (ckpt.parent / "beam_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
