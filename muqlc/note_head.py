"""MuQ-LC + NoteHead: replace MuQ-LC's rule-based class decision (Eq. 18-20) with a learned
note-level classifier on the frozen, adapted MuQ-LC encoder (B1 best), post hoc.

Inputs come from a finished MuQ-LC run (muqlc/train_onset.py output dir):
  cache/{split}.pkl   per recording: B2 activity probs p [T,7] and the encoder hidden states of every
                      18 s / 6 s-stride window (start frame, n_valid, H [450,1024] fp16)
  pred_{split}.pkl    window-averaged onset probabilities r [T]
  decoder.json        MuQ-LC decoder parameters tuned on validation (theta, NMS, d+, d-, eta_c)

Per-frame encoder features = mean of H over the windows covering the frame (same averaging as
Eq. 14/17). A note is the span from one onset to the next (capped at MAX_SEG frames).
  train   segments from ground-truth onsets (unique onset times); target = classes with an event
          at that onset
  decode  candidates = MuQ-LC's own onset peaks + NMS (theta / NMS from decoder.json, unchanged),
          class c accepted at candidate tau if the note probability >= eta'_c (tuned per class on
          validation, same grid and tie rule as the MuQ-LC decoder)
So the onset side is exactly MuQ-LC's; only the per-class decision changes. Metric: common.event_f1
(MuQ-LC protocol: 25 Hz, 50 ms, one-to-one per class).

The NoteHead matches function/model.py NoteHead (attention + mean + max pooling + log length,
Linear(3H+1 -> H) -> GELU -> Dropout -> Linear(H -> C)), hidden 256, dropout 0.1.

    python muqlc/note_head.py --run runs/guzheng/muqlc_repro/onset_s42 --seed 42
Output: <run>/note_head_s<seed>/result.json (+ best.pt, log.jsonl)
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode as D  # noqa: E402
from common import CLASS_NAMES, FPS, NUM_CLASSES, SUB_NAME, event_f1, load_split, sub_ma  # noqa: E402

MAX_SEG = 75  # 3 s cap on a note's span (onset -> next onset)


class NoteHead(nn.Module):
    def __init__(self, d_model, n_cls, hidden=256, dropout=0.1, pools=("att", "mean", "max"), use_len=True):
        super().__init__()
        self.pools, self.use_len = tuple(pools), use_len
        self.proj = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout))
        if "att" in self.pools:
            self.att_w = nn.Linear(hidden, hidden)
            self.att_v = nn.Linear(hidden, 1, bias=False)
        self.classifier = nn.Sequential(nn.Linear(len(self.pools) * hidden + int(use_len), hidden), nn.GELU(), nn.Dropout(dropout),
                                        nn.Linear(hidden, n_cls))

    def forward(self, x, segs):
        """x [T, D] one recording; segs LongTensor [S, 2] (start, end). Returns logits [S, C]."""
        h = self.proj(x)
        L = int((segs[:, 1] - segs[:, 0]).max())
        idx = segs[:, :1] + torch.arange(L, device=x.device)[None]  # [S, L]
        mask = idx < segs[:, 1:2]
        hs = h[idx.clamp(max=h.shape[0] - 1)]  # [S, L, H]
        m = mask.unsqueeze(-1).float()
        lens = mask.sum(1, keepdim=True).clamp(min=1).float()
        parts = []
        if "att" in self.pools:
            score = self.att_v(torch.tanh(self.att_w(hs))).squeeze(-1).masked_fill(~mask, float("-inf"))
            parts.append((torch.softmax(score, 1).unsqueeze(-1) * hs).sum(1))
        if "mean" in self.pools:
            parts.append((hs * m).sum(1) / lens)
        if "max" in self.pools:
            parts.append(hs.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values)
        if self.use_len:
            parts.append(torch.log(lens))
        return self.classifier(torch.cat(parts, -1))


def frame_feats(rec_cache, n_frames):
    d = rec_cache["wins"][0][2].shape[-1]
    acc = np.zeros((n_frames, d), np.float32); cnt = np.zeros(n_frames, np.float32)
    for f0, nv, h in rec_cache["wins"]:
        acc[f0:f0 + nv] += h[:nv].float().numpy(); cnt[f0:f0 + nv] += 1
    return (acc / np.maximum(cnt, 1)[:, None]).astype(np.float16)


def t2f(t):
    return int(round(t * FPS - 0.5))  # inverse of decode.tframe


def segments(frames, n_frames):
    frames = sorted(set(min(max(f, 0), n_frames - 1) for f in frames))
    return np.array([(a, min(frames[i + 1] if i + 1 < len(frames) else n_frames, a + MAX_SEG))
                     for i, a in enumerate(frames)], dtype=np.int64).reshape(-1, 2)


def gt_notes(rec):
    """Unique onset times (merged within one frame) -> segments + multi-hot targets."""
    by_f = {}
    for t, c in rec.onsets:
        by_f.setdefault(t2f(t), set()).add(c)
    keys = sorted(by_f)
    merged = []
    for f in keys:
        if merged and f - merged[-1][0] <= 1:
            merged[-1][1].update(by_f[f])
        else:
            merged.append([f, set(by_f[f])])
    segs = segments([f for f, _ in merged], rec.n_frames)
    y = np.zeros((len(segs), NUM_CLASSES), np.float32)
    first = {a: i for i, (a, _) in enumerate(segs)}
    for f, cs in merged:
        i = first[min(max(f, 0), rec.n_frames - 1)]
        y[i, list(cs)] = 1
    return segs, y


def pred_notes(rec, taus, segs):
    """Training targets for segments cut at predicted onsets: a class is positive if it has a reference onset
    within 50 ms of the candidate; candidates without any reference onset stay all-zero (learn to reject)."""
    y = np.zeros((len(segs), NUM_CLASSES), np.float32)
    pos = {a: i for i, (a, _) in enumerate(segs)}
    for t in taus:
        i = pos[min(max(t2f(t), 0), rec.n_frames - 1)]
        for to, c in rec.onsets:
            if abs(to - t) <= 0.05:
                y[i, c] = 1
    return segs, y


@torch.no_grad()
def note_probs(model, feat, segs, dev):
    if len(segs) == 0:
        return np.zeros((0, NUM_CLASSES), np.float32)
    x = torch.from_numpy(feat).to(dev).float()
    return torch.sigmoid(model(x, torch.from_numpy(segs).to(dev))).cpu().numpy()


def vote_probs(p, segs):
    """seg_active voting (scripts/analyze_note_voting.py): mean frame prob over the note's active frames."""
    out = np.zeros((len(segs), NUM_CLASSES), np.float32)
    for i, (a, b) in enumerate(segs):
        seg = p[a:b]
        act = seg.max(1) >= 0.5
        out[i] = (seg[act] if act.any() else seg).mean(0)
    return out


def cand_segments(r, n_frames, prm):
    taus = D.candidates(r, prm["theta"], prm["nms_ms"] / 1000)
    return taus, segments([t2f(t) for t in taus], n_frames)


def decide(taus, segs, probs, eta, n):
    """taus and segs are aligned except when two candidates fall into the same frame (merged)."""
    pos = {a: i for i, (a, _) in enumerate(segs)}
    out = []
    for t in taus:
        i = pos.get(min(max(t2f(t), 0), n - 1))
        if i is None:
            continue
        for c in range(NUM_CLASSES):
            if probs[i, c] >= eta[c]:
                out.append((float(t), c))
    return out


def tune_eta(cands, refs):
    eta_best = [0.5] * NUM_CLASSES; f_best = [-1.0] * NUM_CLASSES
    for eta in D.ETAS:
        pc = event_f1(refs, [decide(t, s, p, [eta] * NUM_CLASSES, n) for t, s, p, n in cands])["per_class_f1"]
        for c, name in enumerate(CLASS_NAMES):
            if D._tie_key(eta, pc[name]) > D._tie_key(eta_best[c], f_best[c]):
                eta_best[c], f_best[c] = eta, pc[name]
    return eta_best, float(np.mean(f_best))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="MuQ-LC onset run dir (cache/, pred_*.pkl, decoder.json)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pools", default="att,mean,max", help="ablation: pooled statistics")
    ap.add_argument("--no_len", action="store_true", help="ablation: drop the log-length input")
    ap.add_argument("--train_segs", default="gt", choices=["gt", "pred", "mix"],
                    help="onsets that cut the training notes (mix: per recording and epoch, 50/50)")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    run = Path(a.run); out = Path(a.out or run / f"note_head_s{a.seed}"); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prm = json.loads((run / "decoder.json").read_text())

    if a.train_segs != "gt":
        from common import OnsetHead
        from train_onset import onset_probs
        ohead = OnsetHead().to(dev)
        ohead.load_state_dict(torch.load(run / "best.pt", map_location="cpu")["head"]); ohead.eval()
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    data = {}
    for s in ("train", "validation", "test"):
        recs = load_split(s)
        cache = pickle.load(open(run / "cache" / f"{s}.pkl", "rb"))
        assert [r.id for r in recs] == [c["id"] for c in cache], s
        pred = pickle.load(open(run / f"pred_{s}.pkl", "rb")) if s != "train" else None
        items = []
        for k, (r, c) in enumerate(zip(recs, cache)):
            it = {"feat": frame_feats(c, r.n_frames), "refs": r.onsets, "n": r.n_frames, "p": c["p"][:r.n_frames]}
            it["gt_segs"], it["gt_y"] = gt_notes(r)
            if s == "train" and a.train_segs != "gt":
                it["pr_segs"], it["pr_y"] = pred_notes(r, *cand_segments(onset_probs(ohead, c, r.n_frames, dev),
                                                                         r.n_frames, prm))
            if pred is not None:
                it["taus"], it["segs"] = cand_segments(pred["r"][k], r.n_frames, prm)
                it["base_events"] = pred["events"][k]
            items.append(it)
        data[s] = items
        print(f"[{s}] {len(items)} recordings, {sum(len(i['gt_segs']) for i in items)} gt notes", flush=True)

    model = NoteHead(data["train"][0]["feat"].shape[1], NUM_CLASSES, pools=a.pools.split(","),
                     use_len=not a.no_len).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    lossf = nn.BCEWithLogitsLoss()

    def evaluate(split, eta=None):
        model.eval()
        cands = [(i["taus"], i["segs"], note_probs(model, i["feat"], i["segs"], dev), i["n"]) for i in data[split]]
        refs = [i["refs"] for i in data[split]]
        if eta is None:
            eta, _ = tune_eta(cands, refs)
        return event_f1(refs, [decide(t, s, p, eta, n) for t, s, p, n in cands]), eta

    best = (-1, None)
    log = open(out / "log.jsonl", "w")
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        order = list(range(len(data["train"]))); random.shuffle(order)
        for k in order:
            it = data["train"][k]
            src = "gt" if a.train_segs == "gt" or (a.train_segs == "mix" and random.random() < 0.5) else "pr"
            if not len(it[src + "_segs"]):
                continue
            x = torch.from_numpy(it["feat"]).to(dev).float()
            z = model(x, torch.from_numpy(it[src + "_segs"]).to(dev))
            loss = lossf(z, torch.from_numpy(it[src + "_y"]).to(dev))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item()
        sched.step()
        mv, eta = evaluate("validation")
        rec = {"epoch": ep, "loss": tot / len(order), "val_event_ma": mv["macro_f1"], "val_event_mi": mv["micro_f1"],
               "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(rec, flush=True)
        if mv["macro_f1"] > best[0]:
            best = (mv["macro_f1"], ep)
            torch.save(model.state_dict(), out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt"))
    mv, eta = evaluate("validation")
    mt, _ = evaluate("test", eta)
    def vote_eval(split, eta=None):  # training-free comparison: segment-average of MuQ-LC frame probs
        cands = [(i["taus"], i["segs"], vote_probs(i["p"], i["segs"]), i["n"]) for i in data[split]]
        refs = [i["refs"] for i in data[split]]
        if eta is None:
            eta, _ = tune_eta(cands, refs)
        return event_f1(refs, [decide(t, s, p, eta, n) for t, s, p, n in cands]), eta

    vv, veta = vote_eval("validation")
    vt, _ = vote_eval("test", veta)
    base = {s: event_f1([i["refs"] for i in data[s]], [i["base_events"] for i in data[s]]) for s in ("validation", "test")}
    sub = sub_ma
    res = {"run": str(run), "seed": a.seed, "best_epoch": best[1], "eta": eta, "decoder": prm, "max_seg": MAX_SEG,
           "pools": a.pools, "use_len": not a.no_len, "train_segs": a.train_segs, "sub_ma": SUB_NAME,
           "muqlc_decoder": {s: {**m, "ma_t": sub(m)} for s, m in base.items()},
           "vote": {"validation": {**vv, "ma_t": sub(vv)}, "test": {**vt, "ma_t": sub(vt)}, "eta": veta},
           "note_head": {"validation": {**mv, "ma_t": sub(mv)}, "test": {**mt, "ma_t": sub(mt)}}}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    for s in ("validation", "test"):
        b, n, v = res["muqlc_decoder"][s], res["note_head"][s], res["vote"][s]
        print(f"{s:10s} vote (seg_active mean) MI/MA/MA-T {100*v['micro_f1']:.1f}/{100*v['macro_f1']:.1f}/{100*v['ma_t']:.1f}")
        print(f"{s:10s} MuQ-LC decoder MI/MA/MA-T {100*b['micro_f1']:.1f}/{100*b['macro_f1']:.1f}/{100*b['ma_t']:.1f}"
              f"  |  + NoteHead {100*n['micro_f1']:.1f}/{100*n['macro_f1']:.1f}/{100*n['ma_t']:.1f}")
        print("   per-class decoder ", {k: round(100 * v, 1) for k, v in b["per_class_f1"].items()})
        print("   per-class NoteHead", {k: round(100 * v, 1) for k, v in n["per_class_f1"].items()})
    print("->", out / "result.json")


if __name__ == "__main__":
    main()
