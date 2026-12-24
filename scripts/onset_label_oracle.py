#!/usr/bin/env python
"""Where do event errors come from: onsets or class readout? (MERT runs, from note_cache; no training)

For one seed, every readout is scored with predicted and with reference onsets:
  frame  baseline model, class read at the onset frame (MERTech post-processing)
  vote   baseline model, onset_only voting
  note   NoteHead model (note_or), note probabilities decide the event class
plus oracle_label: the model's predicted onsets, each matched (one-to-one, <= 50 ms) to a reference onset and given
exactly its classes, unmatched onsets dropped. This is the ceiling set by the predicted onsets alone.
Thresholds are the reported ones (0.5); nothing is tuned. Same event metric as test.py.

    python scripts/onset_label_oracle.py --pair <seed:base_run:base_ckpt:note_run:note_ckpt> --split test --out x.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bootstrap_note_vs_vote as B  # noqa: E402
import note_decode_exp as nd  # noqa: E402
from analyze_note_voting import onset_starts, vote  # noqa: E402
import metrics_ipt  # noqa: E402

TOL_FR = 3  # 50 ms at 75 Hz = 3.75 frames


def oracle_label(onset, y, y_on):
    """Label map holding the reference classes on each matched predicted onset (first frames of the note)."""
    ps, rs = onset_starts(onset, B.ON_TH), onset_starts(y_on.astype(np.float32), 0.5)
    out = np.zeros(y.shape, np.float32); free = set(range(len(rs)))
    pairs = sorted((abs(int(a) - int(rs[j])), i, j) for i, a in enumerate(ps) for j in free if abs(int(a) - int(rs[j])) <= TOL_FR)
    done = set()
    for _, i, j in pairs:
        if i in done or j not in free:
            continue
        done.add(i); free.discard(j)
        e = ps[i + 1] if i + 1 < len(ps) else y.shape[1]
        out[:, ps[i]:min(e, ps[i] + 2)] = y[:, rs[j]:rs[j] + 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seed, br, bk, nr, nk = a.pair.split(":")
    bc, nc = nd.load_cache(br, bk, a.split), nd.load_cache(nr, nk, a.split)
    names = list(metrics_ipt.IPT_NAMES)
    nh = nd.load_note_head(nr, nk, nc[0]["feat"].shape[1], len(names))
    C = {}
    add = lambda k, *x: C.__setitem__(k, C.get(k, 0) + B.chunk_counts(*x))
    for b, n in zip(bc, nc):
        for src in ("pred", "ref"):
            ob = (b["onset"] if src == "pred" else b["y_on"]).astype(np.float32)
            on = (n["onset"] if src == "pred" else n["y_on"]).astype(np.float32)
            p = b["ipt"].astype(np.float32)
            add(f"frame/{src}", p, b["y"], ob, b["y_on"])
            add(f"vote/{src}", vote(p, onset_starts(ob, B.ON_TH), "onset_only", B.FR_TH), b["y"], ob, b["y_on"])
            segs = nd.segs_of(on)
            add(f"note/{src}", nd.write(n["ipt"].astype(np.float32), segs, nd.note_probs(nh, n["feat"], segs), "onset"),
                n["y"], on, n["y_on"])
        add("oracle_label_base", oracle_label(b["onset"].astype(np.float32), b["y"], b["y_on"]), b["y"], b["onset"], b["y_on"])
        add("oracle_label_note", oracle_label(n["onset"].astype(np.float32), n["y"], n["y_on"]), n["y"], n["onset"], n["y_on"])
    sub = [names.index(c) for c in (nd.HUQIN_MA7 if "Normal" in names else [x for x in names if x != "tremolo"])]
    res = {}
    for k, c in C.items():
        den = c[:, 1] + c[:, 2]; f = np.where(den > 0, 2 * c[:, 0] / np.maximum(den, 1), 0.0); s = c.sum(0)
        res[k] = {"MI": 2 * s[0] / (s[1] + s[2]), "MA": f.mean(), "SUB": f[sub].mean(), "P": s[0] / max(s[2], 1), "R": s[0] / s[1],
                  "per_class_f1": dict(zip(names, f.tolist())), "counts": c.tolist()}
    Path(a.out).write_text(json.dumps({"seed": seed, "pair": a.pair, "split": a.split, "classes": names, "res": res}, indent=1, default=float))


if __name__ == "__main__":
    main()
