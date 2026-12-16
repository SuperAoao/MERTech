#!/usr/bin/env python
"""Training-free check of note-level pooling: average IPT frame probabilities
inside each note segment and broadcast the mean back to the segment's frames.

Segments come from onset rising edges (predicted onset >= onset_th, or the
ground-truth onset label for the oracle variant): [onset_k, onset_{k+1}).
Frames before the first onset of a chunk are left unchanged.

Variants
  none         original predictions
  seg_all      mean over the whole segment, written to the whole segment
  seg_active   mean over the segment's active frames (max class prob >= frame_th),
               written only to those frames (silence between notes untouched)
  onset_only   seg_active mean written only to the first ONSET_SPAN frames of the
               segment (changes the event label, leaves the rest of the note's frames)
  *_gt         same with ground-truth onsets (oracle segmentation)

  python scripts/analyze_note_voting.py --run runs/guzheng/<run> [--run ...] [--split validation]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "function"))

from analyze_boundary_errors import predict  # noqa: E402
from experiment_config import find_best_checkpoint  # noqa: E402
import metrics_ipt  # noqa: E402
from metrics_ipt import evaluate_ipt_chunks  # noqa: E402

ONSET_SPAN = 4


def onset_starts(onset_row: np.ndarray, th: float) -> np.ndarray:
    b = (onset_row >= th).astype(np.int8)
    return np.nonzero(np.diff(np.r_[0, b]) == 1)[0]


def vote(p: np.ndarray, starts: np.ndarray, mode: str, frame_th: float) -> np.ndarray:
    out = p.copy()
    T = p.shape[1]
    bounds = list(starts) + [T]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        seg = p[:, a:b]
        if mode == "seg_all":
            out[:, a:b] = seg.mean(1, keepdims=True)
            continue
        active = seg.max(0) >= frame_th
        if not active.any():
            continue
        m = seg[:, active].mean(1, keepdims=True)
        if mode == "seg_active":
            idx = np.nonzero(active)[0] + a
            out[:, idx] = m
        elif mode == "onset_only":
            out[:, a:min(b, a + ONSET_SPAN)] = m
    return out


HUQIN_MA7 = ["Normal", "Vibrato", "UPort", "DPort", "Trill", "DTG", "Tremolo"]  # >= 10 test events


def summarize(res):
    """Frame and event MI/MA plus a sub-MA (Tech99: MA-T without tremolo; HuQin: MA7) and per-class F1."""
    names = list(metrics_ipt.IPT_NAMES)
    f, e = res["frame"], res["event"]
    fpc, epc = [float(x) for x in f["per_class_f1"]], [float(x) for x in e["per_class_f1"]]
    sub = [names.index(c) for c in (HUQIN_MA7 if "Normal" in names else [n for n in names if n != "tremolo"])]
    return {
        "frame_mi": f["micro_f1"], "frame_ma": f["macro_f1"], "frame_sub": float(np.mean([fpc[i] for i in sub])),
        "event_mi": e["micro_f1"], "event_ma": e["macro_f1"], "event_sub": float(np.mean([epc[i] for i in sub])),
        "frame_per_class": fpc, "event_per_class": epc, "classes": names,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--onset-th", type=float, default=0.5)
    ap.add_argument("--frame-th", type=float, default=0.5)
    ap.add_argument("--checkpoint", default=None, help="checkpoint file name inside each run (default: best_e_*)")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "analysis" / "note_voting.json"))
    args = ap.parse_args()

    all_res = {}
    for run in args.run:
        rd = Path(run).resolve()
        ck = (rd / args.checkpoint) if args.checkpoint else Path(find_best_checkpoint(str(rd)))
        P, T, PO, TO = predict(rd, ck, args.split)
        name = rd.relative_to(ROOT / "runs").as_posix()
        rows = {}
        for variant in ["none", "seg_all", "seg_active", "onset_only", "seg_active_gt", "onset_only_gt"]:
            if variant == "none":
                Pv = P
            else:
                mode = variant.replace("_gt", "")
                src = TO if variant.endswith("_gt") else PO
                Pv = [vote(p, onset_starts(o[0], args.onset_th if src is PO else 0.5), mode, args.frame_th)
                      for p, o in zip(P, src)]
            r = evaluate_ipt_chunks(Pv, T, PO, TO, onset_th=args.onset_th, frame_th=args.frame_th)
            rows[variant] = summarize(r)
        all_res[f"{name}::{ck.name}"] = rows
        print(f"\n=== {name}  {ck.name}  ({args.split})")
        names = list(metrics_ipt.IPT_NAMES)
        print(f"{'variant':14s} {'fMI':>6s} {'fMA':>6s} {'fSUB':>6s} {'eMI':>6s} {'eMA':>6s} {'eSUB':>6s}   (SUB = MA7 / MA-T)")
        for v, s in rows.items():
            print(f"{v:14s} " + " ".join(f"{s[k]*100:6.2f}" for k in ["frame_mi", "frame_ma", "frame_sub", "event_mi", "event_ma", "event_sub"]))
        for key, lab in (("frame_per_class", "frame F1"), ("event_per_class", "event F1")):
            print(f"\n  per-class {lab}: " + " ".join(f"{n[:7]:>7s}" for n in names))
            for v, s in rows.items():
                print(f"  {v:14s}        " + " ".join(f"{x*100:7.1f}" for x in s[key]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_res, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
