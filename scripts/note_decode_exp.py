#!/usr/bin/env python
"""Decoding experiments for NoteHead runs on cached outputs (scripts/note_cache.py); no training.

  A  note_or      NoteHead note probability written on each predicted note's first ONSET_SPAN frames
                  (= note_head_decision: onset_replace; the reference).
  B  fill         note probability written over the whole note (frame output replaced by the note label).
  B2 fill_max     max(frame output, note probability) over the whole note.
  C  recover      add pseudo-onsets where the frame output switches a technique on but no predicted onset
                  is near, re-segment, re-run the NoteHead (weights from the checkpoint) on all notes,
                  then decode as note_or. Two candidate sources:
                    frame:    rising edge of a class (prob >= th, off for >= gap frames before, on for >= L after)
                    lowonset: local maxima of the onset curve in [lo, onset_th) with some class active nearby
                  Hyper-parameters are chosen on validation (event sub-MA), then applied to test.

    python scripts/note_decode_exp.py --run runs/huqin/huqin_lrfix/mertech_baseline_note_s42 --name hq_note_s42
Results: experiments/analysis/note_decode/<name>.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "function"))

import metrics_ipt  # noqa: E402
from metrics_ipt import evaluate_ipt_chunks  # noqa: E402

ONSET_SPAN = 4
ONSET_TH = 0.5
FRAME_TH = 0.5
HUQIN_MA7 = ["Normal", "Vibrato", "UPort", "DPort", "Trill", "DTG", "Tremolo"]
OUT_DIR = ROOT / "experiments" / "analysis" / "note_decode"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_cache(run, ckpt, split):
    with open(Path(run) / "note_cache" / ckpt / f"{split}.pkl", "rb") as f:
        d = pickle.load(f)
    metrics_ipt.IPT_NAMES = list(d["meta"]["classes"])
    metrics_ipt.NUM_LABELS = len(d["meta"]["classes"])
    return d["chunks"]


def load_note_head(run, ckpt, d_model, n_cls):
    import model as model_mod  # function/model.py
    sd = torch.load(Path(run) / ckpt, map_location="cpu")
    if not isinstance(sd, dict):
        sd = sd.state_dict()
    sd = {k[len("note_head."):]: v for k, v in sd.items() if k.startswith("note_head.")}
    hidden = sd["proj.0.weight"].shape[0]
    nh = model_mod.NoteHead(d_model, n_cls, hidden=hidden, dropout=0.0, broadcast="segment")
    nh.load_state_dict(sd)
    return nh.to(DEV).eval()


def rising(b):
    b = b.astype(np.int8)
    return np.nonzero(np.diff(np.r_[0, b]) == 1)[0]


def segs_of(onset_prob):
    st = rising(onset_prob >= ONSET_TH)  # model uses >= threshold
    t = len(onset_prob)
    return [(int(a), int(st[i + 1]) if i + 1 < len(st) else t) for i, a in enumerate(st)]


def note_probs(nh, feat, segs):
    if not segs:
        return np.zeros((0, nh.num_classes), np.float32)
    x = torch.tensor(feat.astype(np.float32), device=DEV)[None]
    s = torch.tensor([(0, a, b) for a, b in segs], dtype=torch.long, device=DEV)
    with torch.no_grad():
        logits, _, _ = nh(x, s)
    return torch.sigmoid(logits).cpu().numpy()


def summarize(res):
    names = list(metrics_ipt.IPT_NAMES)
    f, e = res["frame"], res["event"]
    fpc, epc = [float(x) for x in f["per_class_f1"]], [float(x) for x in e["per_class_f1"]]
    sub = [names.index(c) for c in (HUQIN_MA7 if "Normal" in names else [n for n in names if n != "tremolo"])]
    out = dict(frame_mi=f["micro_f1"], frame_ma=f["macro_f1"], frame_sub=float(np.mean([fpc[i] for i in sub])),
               event_mi=e["micro_f1"], event_ma=e["macro_f1"], event_sub=float(np.mean([epc[i] for i in sub])),
               frame_per_class=fpc, event_per_class=epc, classes=names)
    for k in ("precision", "recall"):
        if k in e:
            out["event_" + k] = float(e[k])
    return out


def evaluate(chunks, probs, onsets):
    P = [p.astype(np.float32) for p in probs]
    T = [c["y"].astype(np.float32) for c in chunks]
    PO = [o.astype(np.float32)[None, :] for o in onsets]
    TO = [c["y_on"].astype(np.float32)[None, :] for c in chunks]
    return summarize(evaluate_ipt_chunks(P, T, PO, TO, onset_th=ONSET_TH, frame_th=FRAME_TH))


def write(p, segs, nps, mode):
    out = p.copy()
    for (a, b), v in zip(segs, nps):
        if mode == "onset":
            out[:, a:min(b, a + ONSET_SPAN)] = v[:, None]
        elif mode == "fill":
            out[:, a:b] = v[:, None]
        elif mode == "fill_max":
            out[:, a:b] = np.maximum(out[:, a:b], v[:, None])
    return out


# ---------------------------------------------------------------- onset recovery candidates

def cand_frame(p, onset, th, min_len, gap, k):
    on_bin = onset >= ONSET_TH
    near = np.zeros_like(on_bin)
    for t in np.nonzero(on_bin)[0]:
        near[max(0, t - k):t + k + 1] = True
    t_len = p.shape[1]
    cands = set()
    for c in range(p.shape[0]):
        act = p[c] >= th
        for t in rising(act):
            if t < gap or act[t - gap:t].any():
                continue
            if t + min_len > t_len or not act[t:t + min_len].all():
                continue
            if not near[t]:
                cands.add(int(t))
    return sorted(cands)


def cand_lowonset(p, onset, lo, k, act_win=2):
    on_bin = onset >= ONSET_TH
    near = np.zeros_like(on_bin)
    for t in np.nonzero(on_bin)[0]:
        near[max(0, t - k):t + k + 1] = True
    cands = []
    o = onset.astype(np.float32)
    for t in range(1, len(o) - 1):
        if lo <= o[t] < ONSET_TH and o[t] >= o[t - 1] and o[t] > o[t + 1] and not near[t]:
            if (p[:, t:t + act_win + 1].max() >= FRAME_TH):
                cands.append(t)
    return cands


def merge_close(cands, min_dist):
    out = []
    for t in sorted(cands):
        if not out or t - out[-1] >= min_dist:
            out.append(t)
    return out


def add_onsets(onset, cands):
    o = onset.astype(np.float32).copy()
    for t in cands:
        if t > 0 and o[t - 1] >= ONSET_TH:
            continue
        o[t] = 1.0
        if t + 1 < len(o) and o[t + 1] >= ONSET_TH:
            continue  # merges into the following predicted run; rising edge moves to t
    return o


def decode_recover(nh, chunks, base, cfg):
    probs, onsets, n_added = [], [], 0
    for c, p in zip(chunks, base):
        onset = c["onset"].astype(np.float32)
        if cfg["src"] == "frame":
            cands = cand_frame(p, onset, cfg["th"], cfg["min_len"], cfg["gap"], cfg["k"])
        else:
            cands = cand_lowonset(p, onset, cfg["lo"], cfg["k"])
        cands = merge_close(cands, cfg["k"])
        n_added += len(cands)
        o = add_onsets(onset, cands)
        segs = segs_of(o)
        probs.append(write(p, segs, note_probs(nh, c["feat"], segs), "onset"))
        onsets.append(o)
    return probs, onsets, n_added


def grid():
    for th, ml, k in itertools.product([0.5, 0.7], [3, 6, 10], [4, 8]):
        yield dict(src="frame", th=th, min_len=ml, gap=4, k=k)
    for lo, k in itertools.product([0.15, 0.25, 0.35], [4, 8]):
        yield dict(src="lowonset", lo=lo, k=k)


def fmt(s):
    r = "fMI %5.1f fMA %5.1f fSUB %5.1f | eMI %5.1f eMA %5.1f eSUB %5.1f" % tuple(
        100 * s[k] for k in ("frame_mi", "frame_ma", "frame_sub", "event_mi", "event_ma", "event_sub"))
    if "event_precision" in s:
        r += " (P %5.1f R %5.1f)" % (100 * s["event_precision"], 100 * s["event_recall"])
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    ckpt = args.checkpoint or sorted(p.name for p in run.glob("best_e_*"))[-1]
    data = {s: load_cache(run, ckpt, s) for s in ("validation", "test")}
    c0 = data["validation"][0]
    nh = load_note_head(run, ckpt, c0["feat"].shape[1], c0["y"].shape[0])

    # sanity: recomputed note logits == cached ones
    diffs = []
    for c in data["validation"][:20]:
        if c.get("note_segs") is not None and len(c["note_segs"]):
            segs = [(int(a), int(b)) for a, b in c["note_segs"]]
            diffs.append(np.abs(note_probs(nh, c["feat"], segs) - 1 / (1 + np.exp(-c["note_logits"]))).max())
    print("sanity max |p_recomputed - p_cached| = %.4f" % (max(diffs) if diffs else -1))

    res = {"run": str(run), "checkpoint": ckpt, "sanity_max_abs_diff": float(max(diffs) if diffs else -1)}
    fixed = {}
    for split, chunks in data.items():
        base = [c["ipt"].astype(np.float32) for c in chunks]  # fused output (frame + gated note)
        onsets = [c["onset"].astype(np.float32) for c in chunks]
        segl = [segs_of(o) for o in onsets]
        nps = [note_probs(nh, c["feat"], s) for c, s in zip(chunks, segl)]
        rows = {"fused (add)": evaluate(chunks, base, onsets)}
        for mode, label in (("onset", "A note_or"), ("fill", "B fill"), ("fill_max", "B2 fill_max")):
            rows[label] = evaluate(chunks, [write(p, s, v, mode) for p, s, v in zip(base, segl, nps)], onsets)
        # upper bound: ground-truth onsets, NoteHead decides
        gsegs = [segs_of(c["y_on"].astype(np.float32)) for c in chunks]
        rows["oracle onsets + note_or"] = evaluate(
            chunks, [write(p, s, note_probs(nh, c["feat"], s), "onset") for p, s, c in zip(base, gsegs, chunks)],
            [c["y_on"].astype(np.float32) for c in chunks])
        fixed[split] = rows
        print("\n=== %s" % split)
        for k, s in rows.items():
            print("  %-26s %s" % (k, fmt(s)))
    res["fixed"] = fixed

    # onset recovery: tune on validation
    print("\n--- onset recovery grid (validation)")
    vchunks = data["validation"]
    vbase = [c["ipt"].astype(np.float32) for c in vchunks]
    ref = fixed["validation"]["A note_or"]["event_sub"]
    tried = []
    for cfg in grid():
        pr, on, n = decode_recover(nh, vchunks, vbase, cfg)
        s = evaluate(vchunks, pr, on)
        tried.append(dict(cfg=cfg, added=n, **{k: s[k] for k in s if not k.endswith("per_class") and k != "classes"}))
        print("  %-60s +%4d onsets  %s  d_eSUB %+5.1f" % (json.dumps(cfg), n, fmt(s), 100 * (s["event_sub"] - ref)))
    best = max(tried, key=lambda r: r["event_sub"])
    print("best on validation: %s" % json.dumps(best["cfg"]))
    res["recover_grid_validation"] = tried
    res["recover_best_cfg"] = best["cfg"]
    rec = {}
    for split, chunks in data.items():
        base = [c["ipt"].astype(np.float32) for c in chunks]
        pr, on, n = decode_recover(nh, chunks, base, best["cfg"])
        rec[split] = dict(added_onsets=n, **evaluate(chunks, pr, on))
        print("  C recover (%s, +%d onsets)  %s" % (split, n, fmt(rec[split])))
    res["recover_best"] = rec
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{args.name}.json"
    p.write_text(json.dumps(res, indent=1))
    print("-> %s" % p)


if __name__ == "__main__":
    main()
