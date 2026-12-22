#!/usr/bin/env python
"""Post-hoc note-level IPT experiments on cached outputs of a frozen run (scripts/note_cache.py).

Goal: find note-level information that beats training-free onset_only voting.

  diag   compare, on one cache, the decision rules: frame output, fused output (NoteHead runs),
         onset_only voting, and NoteHead note logits written straight into the note's onset frames.
  train  train a small note classifier on the cached frame features of a frozen backbone and write
         its note decision into each predicted note's first ONSET_SPAN frames (same place voting writes).
         The classifier always sees the voting vector and starts from it (logit(vote) + learned delta,
         delta initialised to 0), so it begins exactly at the voting result; any gain comes from the
         extra inputs:
           --feat    attention/mean/max pooled backbone features (as in NoteHead)
           --pitch   pitch-trajectory features from the pitch head (shape of the f0 curve inside the
                     note, slope, range, oscillation, pitch step to the previous/next note)
           --ctx     BiGRU over the notes of a chunk (neighbouring-note context)
           --segs    gt | pred | mix  segments used for training (test always uses predicted onsets)

    python scripts/posthoc_note.py diag  --cache runs/huqin/huqin_lrfix/mertech_baseline_note_s42/note_cache/best_e_285
    python scripts/posthoc_note.py train --cache runs/huqin/huqin_lrfix/mertech_baseline_s42/note_cache/best_e_295 \
        --name hq_base_pitch_ctx --feat --pitch --ctx --segs mix
Results: experiments/analysis/posthoc_note/<name>.json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "function"))

import metrics_ipt  # noqa: E402
from metrics_ipt import evaluate_ipt_chunks  # noqa: E402

ONSET_SPAN = 4
NP = 16  # resampled points of the pitch trajectory
HUQIN_MA7 = ["Normal", "Vibrato", "UPort", "DPort", "Trill", "DTG", "Tremolo"]
OUT_DIR = ROOT / "experiments" / "analysis" / "posthoc_note"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ data

def load_cache(cache_dir, split):
    with open(Path(cache_dir) / f"{split}.pkl", "rb") as f:
        d = pickle.load(f)
    classes = d["meta"].get("classes")
    if classes:
        metrics_ipt.IPT_NAMES = list(classes)
        metrics_ipt.NUM_LABELS = len(classes)
    return d


def rising(b):
    b = b.astype(np.int8)
    return np.nonzero(np.diff(np.r_[0, b]) == 1)[0]


def segments(starts, t_len):
    bounds = list(starts) + [t_len]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def vote_vector(p, a, b, frame_th=0.5):
    """onset_only voting value: mean IPT prob over the note's active frames (max prob >= th)."""
    seg = p[:, a:b]
    active = seg.max(0) >= frame_th
    return seg[:, active].mean(1) if active.any() else None


def note_target(y, a, b):
    """Class on if it covers >= 50% of the note's labelled frames (same rule as NoteHead training)."""
    seg = y[:, a:b]
    lab = seg.max(0) >= 1
    if not lab.any():
        return np.zeros(y.shape[0], np.float32)
    return (seg[:, lab].mean(1) >= 0.5).astype(np.float32)


def pitch_curve(pitch, a, b):
    """Expected pitch (bins) and confidence per frame from the pitch head."""
    q = pitch[:, a:b].astype(np.float32)
    s = q.sum(0) + 1e-6
    e = (q * np.arange(q.shape[0])[:, None]).sum(0) / s
    conf = q.max(0)
    return e, conf


def pitch_features(pitch, a, b, prev_med, next_med):
    e, conf = pitch_curve(pitch, a, b)
    w = conf >= 0.3
    ew = e[w] if w.sum() >= 2 else e
    med = float(np.median(ew))
    n = b - a
    xs = np.linspace(0, n - 1, NP)
    traj = np.interp(xs, np.arange(n), e) - med
    ctraj = np.interp(xs, np.arange(n), conf)
    if len(ew) >= 2:
        slope = np.polyfit(np.arange(len(ew)), ew, 1)[0] * len(ew)
        resid = ew - np.polyval(np.polyfit(np.arange(len(ew)), ew, 1), np.arange(len(ew)))
        osc = float(((resid[1:] * resid[:-1]) < 0).sum()) / max(1, len(ew))
        std = float(resid.std())
    else:
        slope, osc, std = 0.0, 0.0, 0.0
    head = float(e[: max(1, n // 4)].mean() - med)
    tail = float(e[-max(1, n // 4):].mean() - med)
    rng = float(ew.max() - ew.min()) if len(ew) else 0.0
    dp = 0.0 if prev_med is None else med - prev_med
    dn = 0.0 if next_med is None else next_med - med
    scal = [slope, osc, std, head, tail, rng, dp, dn, float(conf.mean())]
    feats = np.concatenate([np.clip(traj, -6, 6) / 6.0, ctraj, np.clip(np.array(scal), -12, 12) / 6.0])
    return feats.astype(np.float32), med


def note_table(chunk, segs, with_pitch):
    """Per-note static inputs for one chunk and one segmentation."""
    p = chunk["ipt_fr"].astype(np.float32)
    rows = []
    meds = []
    if with_pitch:
        meds = [pitch_features(chunk["pitch"], a, b, None, None)[1] for a, b in segs]
    for k, (a, b) in enumerate(segs):
        v = vote_vector(p, a, b)
        has_vote = v is not None
        if v is None:
            v = p[:, a:b].mean(1)
        pf = None
        if with_pitch:
            pf, _ = pitch_features(chunk["pitch"], a, b, meds[k - 1] if k > 0 else None,
                                   meds[k + 1] if k + 1 < len(segs) else None)
        rows.append(dict(a=a, b=b, vote=v.astype(np.float32), has_vote=has_vote,
                         tgt=note_target(chunk["y"], a, b), pf=pf))
    return rows


def prep(cache, with_pitch, seg_kinds):
    out = []
    for ch in cache["chunks"]:
        t_len = ch["y"].shape[1]
        item = dict(chunk=ch)
        for kind in seg_kinds:
            src = ch["y_on"] if kind == "gt" else (ch["onset"].astype(np.float32) >= 0.5)
            item[kind] = note_table(ch, segments(rising(src), t_len), with_pitch)
        out.append(item)
    return out


# ------------------------------------------------------------------ evaluation

def summarize(res):
    names = list(metrics_ipt.IPT_NAMES)
    f, e = res["frame"], res["event"]
    fpc, epc = [float(x) for x in f["per_class_f1"]], [float(x) for x in e["per_class_f1"]]
    sub = [names.index(c) for c in (HUQIN_MA7 if "Normal" in names else [n for n in names if n != "tremolo"])]
    return dict(frame_mi=f["micro_f1"], frame_ma=f["macro_f1"], frame_sub=float(np.mean([fpc[i] for i in sub])),
                event_mi=e["micro_f1"], event_ma=e["macro_f1"], event_sub=float(np.mean([epc[i] for i in sub])),
                frame_per_class=fpc, event_per_class=epc, classes=names)


def evaluate(chunks, probs):
    P = [p.astype(np.float32) for p in probs]
    T = [c["y"].astype(np.float32) for c in chunks]
    PO = [c["onset"].astype(np.float32)[None, :] for c in chunks]
    TO = [c["y_on"].astype(np.float32)[None, :] for c in chunks]
    return summarize(evaluate_ipt_chunks(P, T, PO, TO, onset_th=0.5, frame_th=0.5))


def write_onset(p, notes, values):
    out = p.copy()
    for n, v in zip(notes, values):
        out[:, n["a"]:min(n["b"], n["a"] + ONSET_SPAN)] = v[:, None]
    return out


def fmt(s):
    return "fMI %5.1f fMA %5.1f fSUB %5.1f | eMI %5.1f eMA %5.1f eSUB %5.1f" % tuple(
        100 * s[k] for k in ("frame_mi", "frame_ma", "frame_sub", "event_mi", "event_ma", "event_sub"))


# ------------------------------------------------------------------ diag

def cmd_diag(args):
    res = {}
    for split in args.splits:
        cache = load_cache(args.cache, split)
        chunks = cache["chunks"]
        items = prep(cache, False, ["pred"])
        rows = {}
        fused = [c["ipt"].astype(np.float32) for c in chunks]
        frame = [c["ipt_fr"].astype(np.float32) for c in chunks]
        rows["fused (test.py output)"] = evaluate(chunks, fused)
        rows["frame only (no NoteHead)"] = evaluate(chunks, frame)
        def vote_on(p, notes):
            # no active frame -> mean of the note (all < th, so the thresholded result is unchanged)
            return [v if v is not None else p[:, n["a"]:n["b"]].mean(1)
                    for n, v in ((n, vote_vector(p, n["a"], n["b"])) for n in notes)]
        rows["fused + onset_only vote"] = evaluate(chunks, [
            write_onset(p, it["pred"], vote_on(p, it["pred"])) for p, it in zip(fused, items)])
        rows["frame + onset_only vote"] = evaluate(chunks, [
            write_onset(p, it["pred"], [n["vote"] for n in it["pred"]]) for p, it in zip(frame, items)])
        if "note_logits" in chunks[0] or any("note_logits" in c for c in chunks):
            def note_probs(c):
                segs = c.get("note_segs")
                if segs is None or len(segs) == 0:
                    return []
                return [dict(a=int(a), b=int(b)) for a, b in segs], 1 / (1 + np.exp(-c["note_logits"]))
            for base_name, base in (("frame", frame), ("fused", fused)):
                outs = []
                for p, c in zip(base, chunks):
                    r = note_probs(c)
                    outs.append(p if not r else write_onset(p, r[0], list(r[1])))
                rows["%s + NoteHead note logits at onset" % base_name] = evaluate(chunks, outs)
        res[split] = rows
        print("\n=== %s  %s" % (args.cache, split))
        for k, s in rows.items():
            print("  %-40s %s" % (k, fmt(s)))
    save(args.name or ("diag_" + Path(args.cache).parent.parent.name), dict(mode="diag", cache=args.cache, results=res))


# ------------------------------------------------------------------ model

class NoteNet(nn.Module):
    def __init__(self, d_feat, n_cls, n_pitch, use_feat, use_pitch, use_ctx, hidden=128, dropout=0.2,
                 use_vote=True):
        super().__init__()
        self.use_feat, self.use_pitch, self.use_ctx, self.use_vote = use_feat, use_pitch, use_ctx, use_vote
        d_in = n_cls if use_vote else 0  # vote vector (as logits); --no_vote: plain NoteHead as in muqlc/note_head.py
        if use_feat:
            self.proj = nn.Sequential(nn.Linear(d_feat, hidden), nn.GELU(), nn.Dropout(dropout))
            self.att = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            d_in += 3 * hidden + 1
        if use_pitch:
            d_in += n_pitch
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout))
        if use_ctx:
            self.gru = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(hidden, n_cls)
        if use_vote:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, batch):
        vote_logit = torch.logit(batch["vote"].clamp(1e-4, 1 - 1e-4))
        parts = [vote_logit] if self.use_vote else []
        if self.use_feat:
            h = self.proj(batch["feat"])  # [S, L, H]
            m = batch["mask"]
            sc = self.att(h).squeeze(-1).masked_fill(~m, float("-inf"))
            a = torch.softmax(sc, 1).unsqueeze(-1)
            mf = m.unsqueeze(-1).float()
            lens = mf.sum(1).clamp(min=1)
            parts += [(a * h).sum(1), (h * mf).sum(1) / lens,
                      h.masked_fill(~m.unsqueeze(-1), float("-inf")).max(1).values, torch.log(lens)]
        if self.use_pitch:
            parts.append(batch["pf"])
        z = self.inp(torch.cat(parts, -1))
        if self.use_ctx:
            # notes are ordered by chunk then time; run the GRU per chunk (padded)
            idx = batch["chunk_of_note"]
            n_ch = int(idx.max().item()) + 1
            counts = torch.bincount(idx, minlength=n_ch)
            L = int(counts.max().item())
            pos = torch.cat([torch.arange(int(c), device=z.device) for c in counts])
            pad = z.new_zeros(n_ch, L, z.shape[-1])
            pad[idx, pos] = z
            packed = nn.utils.rnn.pack_padded_sequence(pad, counts.cpu().clamp(min=1), batch_first=True,
                                                       enforce_sorted=False)
            o, _ = self.gru(packed)
            o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=L)
            z = z + o[idx, pos]
        return vote_logit + self.out(z) if self.use_vote else self.out(z)


def make_batch(items, kind_for_item, use_feat, use_pitch, max_len=400):
    votes, pfs, tgts, chunk_idx, feats, lens = [], [], [], [], [], []
    for ci, (it, kind) in enumerate(zip(items, kind_for_item)):
        feat = it["chunk"]["feat"]
        for n in it[kind]:
            votes.append(n["vote"])
            tgts.append(n["tgt"])
            chunk_idx.append(ci)
            if use_pitch:
                pfs.append(n["pf"])
            if use_feat:
                f = feat[n["a"]:min(n["b"], n["a"] + max_len)]
                feats.append(f)
                lens.append(len(f))
    if not votes:
        return None
    b = dict(vote=torch.tensor(np.stack(votes), device=DEV), tgt=torch.tensor(np.stack(tgts), device=DEV),
             chunk_of_note=torch.tensor(chunk_idx, device=DEV))
    if use_pitch:
        b["pf"] = torch.tensor(np.stack(pfs), device=DEV)
    if use_feat:
        L = max(lens)
        arr = np.zeros((len(feats), L, feats[0].shape[1]), np.float32)
        m = np.zeros((len(feats), L), bool)
        for i, f in enumerate(feats):
            arr[i, :len(f)] = f
            m[i, :len(f)] = True
        b["feat"] = torch.tensor(arr, device=DEV)
        b["mask"] = torch.tensor(m, device=DEV)
    return b


def predict_items(net, items, use_feat, use_pitch, bs=32):
    net.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            grp = items[i:i + bs]
            b = make_batch(grp, ["pred"] * len(grp), use_feat, use_pitch)
            if b is None:
                probs += [it["chunk"]["ipt_fr"].astype(np.float32) for it in grp]
                continue
            note_p = torch.sigmoid(net(b)).cpu().numpy()
            k = 0
            for it in grp:
                n = len(it["pred"])
                probs.append(write_onset(it["chunk"]["ipt_fr"].astype(np.float32), it["pred"], list(note_p[k:k + n])))
                k += n
    return probs


def cmd_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    kinds = sorted({"pred", "gt"} if args.segs == "mix" else {args.segs, "pred"})
    t0 = time.time()
    data = {}
    for split in ("train", "validation", "test"):
        cache = load_cache(args.cache, split)
        data[split] = prep(cache, args.pitch, kinds if split == "train" else ["pred"])
    print("prepared caches in %.0fs" % (time.time() - t0), flush=True)
    ex = data["train"][0]
    n_cls = ex["chunk"]["y"].shape[0]
    d_feat = ex["chunk"]["feat"].shape[1]
    n_pitch = NP * 2 + 9
    net = NoteNet(d_feat, n_cls, n_pitch, args.feat, args.pitch, args.ctx, args.hidden, args.dropout,
                  use_vote=not args.no_vote).to(DEV)
    # class-balanced positive weights over training notes
    tg = np.stack([n["tgt"] for it in data["train"] for n in it[kinds[0]]])
    pos = tg.sum(0)
    pw = np.clip(np.sqrt((len(tg) - pos) / np.maximum(pos, 1)), 1, 10).astype(np.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEV))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)

    chunks_val = [it["chunk"] for it in data["validation"]]
    base_val = evaluate(chunks_val, [write_onset(it["chunk"]["ipt_fr"].astype(np.float32), it["pred"],
                                                 [n["vote"] for n in it["pred"]]) for it in data["validation"]])
    print("val voting  %s" % fmt(base_val), flush=True)
    best, best_ep, best_state, history = -1.0, -1, None, []
    for ep in range(args.epochs):
        net.train()
        order = list(range(len(data["train"])))
        random.shuffle(order)
        tot = 0.0
        for i in range(0, len(order), args.bs):
            grp = [data["train"][j] for j in order[i:i + args.bs]]
            kind = [random.choice(["gt", "pred"]) if args.segs == "mix" else args.segs for _ in grp]
            b = make_batch(grp, kind, args.feat, args.pitch)
            if b is None:
                continue
            loss = lossf(net(b), b["tgt"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        sv = evaluate(chunks_val, predict_items(net, data["validation"], args.feat, args.pitch))
        history.append(dict(epoch=ep, loss=tot, **{k: sv[k] for k in ("event_mi", "event_ma", "event_sub", "frame_sub")}))
        star = ""
        if sv[args.select] > best:
            best, best_ep, star = sv[args.select], ep, " *"
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        print("ep %2d loss %.3f  val %s%s" % (ep, tot, fmt(sv), star), flush=True)
        if ep - best_ep >= args.patience:
            break
    net.load_state_dict(best_state)
    res = {}
    for split in ("validation", "test"):
        chunks = [it["chunk"] for it in data[split]]
        vote = evaluate(chunks, [write_onset(it["chunk"]["ipt_fr"].astype(np.float32), it["pred"],
                                             [n["vote"] for n in it["pred"]]) for it in data[split]])
        none = evaluate(chunks, [it["chunk"]["ipt_fr"].astype(np.float32) for it in data[split]])
        ours = evaluate(chunks, predict_items(net, data[split], args.feat, args.pitch))
        res[split] = {"none": none, "onset_only vote": vote, "posthoc NoteNet": ours}
        print("\n=== %s" % split)
        for k, s in res[split].items():
            print("  %-18s %s" % (k, fmt(s)))
    save(args.name, dict(mode="train", cache=args.cache, args=vars(args), best_epoch=best_ep,
                         history=history, results=res, elapsed_s=int(time.time() - t0)))


def save(name, obj):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1))
    print("-> %s" % p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diag")
    d.add_argument("--cache", required=True)
    d.add_argument("--splits", nargs="+", default=["validation", "test"])
    d.add_argument("--name", default=None)
    t = sub.add_parser("train")
    t.add_argument("--cache", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--feat", action="store_true")
    t.add_argument("--pitch", action="store_true")
    t.add_argument("--ctx", action="store_true")
    t.add_argument("--segs", default="mix", choices=["gt", "pred", "mix"])
    t.add_argument("--select", default="event_sub", choices=["event_sub", "event_ma", "event_mi"])
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--patience", type=int, default=10)
    t.add_argument("--bs", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=1e-4)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--dropout", type=float, default=0.2)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--no_vote", action="store_true", help="do not feed or start from the voting vector")
    args = ap.parse_args()
    {"diag": cmd_diag, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
