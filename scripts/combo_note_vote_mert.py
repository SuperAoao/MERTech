#!/usr/bin/env python
"""Vote + NoteHead combination inside one MERT note_or model, on cached outputs (scripts/note_cache.py).

For each predicted note (onset rising edges, as in the model), the vector written into the note's first
ONSET_SPAN frames of the fused output is
    v = w * NoteHead(note) + (1 - w) * vote(note)
where vote = mean of the model's own frame-head probabilities (ipt_fr) over the note's active frames
(onset_only voting; if no frame is active, the frame-head values at the onset frame).
w = 1 is the model's own note_or decision; w = 0 is voting on the same model's frame head.
w in W_GRID is chosen on validation event sub-MA (HuQin MA7 / Tech99 MA-T; ties -> smaller w), test once.

    python scripts/combo_note_vote_mert.py --run runs/huqin/huqin_lrfix/mertech_baseline_note_or_s42 \
        --checkpoint best_e_560 --name hq_note_or_s42
Output: experiments/analysis/combo/<name>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import note_decode_exp as nd  # noqa: E402

W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def vote_vec(pf, a, b):
    seg = pf[:, a:b]
    act = seg.max(0) >= nd.FRAME_TH
    return seg[:, act].mean(1) if act.any() else pf[:, a]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    data = {}
    for split in ("validation", "test"):
        ch = nd.load_cache(a.run, a.checkpoint, split)
        if "nh" not in data:
            import metrics_ipt
            data["nh"] = nd.load_note_head(a.run, a.checkpoint, ch[0]["feat"].shape[1], len(metrics_ipt.IPT_NAMES))
        items = []
        for c in ch:
            on = c["onset"].astype(np.float32)
            segs = nd.segs_of(on)
            pf = c["ipt_fr"].astype(np.float32)
            items.append(dict(chunk=c, on=on, segs=segs, base=c["ipt"].astype(np.float32),
                              pn=nd.note_probs(data["nh"], c["feat"], segs),
                              pv=np.stack([vote_vec(pf, s, e) for s, e in segs]) if segs else np.zeros((0, pf.shape[0]))))
        data[split] = items

    def run(split, w):
        its = data[split]
        probs = [nd.write(i["base"], i["segs"], w * i["pn"] + (1 - w) * i["pv"], "onset") for i in its]
        return nd.evaluate([i["chunk"] for i in its], probs, [i["on"] for i in its])

    val = {w: run("validation", w) for w in W_GRID}
    for w in W_GRID:
        print(f"w={w:.2f} val event MI/MA/sub {nd.fmt(val[w])}", flush=True)
    w_best = max(W_GRID, key=lambda w: (round(val[w]["event_sub"], 6), -w))
    res = {"run": a.run, "checkpoint": a.checkpoint, "w_grid": W_GRID, "w_chosen": w_best,
           "validation": {str(w): val[w] for w in W_GRID}, "test": {}}
    for name, w in (("vote_same_model", 0.0), ("note_or", 1.0), ("combo", w_best)):
        t = run("test", w)
        res["test"][name] = {"w": w, **t}
        print(f"{name:16s} w={w:.2f} test {nd.fmt(t)}", flush=True)
    out = REPO / "experiments" / "analysis" / "combo" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
