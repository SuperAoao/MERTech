#!/usr/bin/env python
"""Learnable correction on the vote, MERT baseline, frozen last-epoch features (experiments/plan_1227_vote_residual_mert.md).

    python scripts/note_residual_mert.py train --run runs/goat/goat/mertech_baseline_s42 --seed 42 --out runs/nh_mert/goat_s42
        needs note_cache/last_model/{train,validation}.pkl; never opens test data. Writes <out>.pt and <out>.json, and the same
        for the control, a NoteHead without the vote (<out>_nh.*, experiments/plan_1228_notehead_control_mert.md)
    python scripts/note_residual_mert.py test --heads runs/nh_mert --out runs/nh_mert/test.json      (once, all heads)
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
import bootstrap_note_vs_vote as B  # noqa: E402
import metrics_ipt  # noqa: E402
import note_decode_exp as nd  # noqa: E402
from bootstrap_readout import f1s  # noqa: E402
from bootstrap_readout_ckpt import counts as readout_counts  # noqa: E402

CK, LOC, PRE, BATCH, HID = "last_model", 12, 9, 16, 256  # 160 ms and 120 ms at 75 Hz
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 2026, 2027, 2028, 2029]


def jobs(which="main"):
    if which == "cv":  # 5-fold, seed 42, supplementary (experiments/plan_1228_cv5_fill.md)
        return {"tech99_cv": [(f"runs/guzheng/tech99_cv_fold{k}/mertech_baseline_s42", f"tech99cv_fold{k}", 42) for k in range(5)],
                "goat_cv": [(f"runs/goat/goat_cv_fold{k}/mertech_baseline_s42", f"goatcv_fold{k}", 42) for k in range(5)]}
    return {"tech99": [(f"runs/guzheng/paper_repro_lrfix/mertech_baseline_s{s}", f"tech99_s{s}", s) for s in SEEDS],
            "huqin": [(f"runs/huqin/huqin_cv_fold{k}/mertech_baseline_s42", f"huqin_fold{k}", 42) for k in range(5)],
            "goat": [(f"runs/goat/goat/mertech_baseline_s{s}", f"goat_s{s}", s) for s in SEEDS],
            # supplementary (experiments/plan_1228_fixed_split_tables.md): not in the mean, not in the pass criterion
            "huqin_fixed": [(f"runs/huqin/huqin_lrfix/mertech_baseline_s{s}", f"huqinfixed_s{s}", s) for s in SEEDS]}


class Correction(nn.Module):
    """CtxHead(nb=1, loc=1, res=1) of muqlc/note_head_ctx.py for concatenated independent chunks of 75 Hz features."""

    def __init__(self, d, n_cls, h=HID, drop=0.1, ctx=True):  # ctx=False: NoteHead of muqlc/note_head.py (current note only, no vote)
        super().__init__(); self.ctx = ctx
        self.proj = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(drop))
        self.att_w = nn.Linear(h, h); self.att_v = nn.Linear(h, 1, bias=False)
        self.classifier = nn.Sequential(nn.Linear(2 * (3 * h + 1) + 1 + 2 * h if ctx else 3 * h + 1, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, n_cls))
        if ctx:
            nn.init.zeros_(self.classifier[-1].weight); nn.init.zeros_(self.classifier[-1].bias)

    def forward(self, x, segs, vote):  # x [T, D]; segs [S, 3]: start, end, start of its chunk; vote [S, C]
        h = self.proj(x); L = int((segs[:, 1] - segs[:, 0]).max())
        idx = segs[:, :1] + torch.arange(L, device=x.device)[None]; mask = idx < segs[:, 1:2]
        hs = h[idx.clamp(max=len(h) - 1)]; m = mask.unsqueeze(-1).float(); lens = m.sum(1).clamp(min=1)
        sc = self.att_v(torch.tanh(self.att_w(hs))).squeeze(-1).masked_fill(~mask, float("-inf"))
        cur = torch.cat([(torch.softmax(sc, 1).unsqueeze(-1) * hs).sum(1), (hs * m).sum(1) / lens,
                         hs.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values, torch.log(lens)], -1)
        if not self.ctx:
            return self.classifier(cur)
        first = torch.ones(len(cur), 1, device=x.device); first[1:, 0] = (segs[1:, 2] != segs[:-1, 2]).float()
        prev = torch.cat([torch.zeros_like(cur[:1]), cur[:-1]]) * (1 - first)
        on = (hs * m)[:, :LOC].sum(1) / m[:, :LOC].sum(1).clamp(min=1)
        b = segs[:, :1] - torch.arange(1, PRE + 1, device=x.device)[None]; bm = (b >= segs[:, 2:3]).unsqueeze(-1).float()
        pre = (h[b.clamp(min=0)] * bm).sum(1) / bm.sum(1).clamp(min=1)
        return self.classifier(torch.cat([cur, prev, first, on, pre], -1)) + torch.logit(vote.clamp(0.01, 0.99))


def item(c, gt):
    """One chunk -> features, segments, vote per segment, targets (gt) or evaluation data."""
    p = c["ipt"].astype(np.float32); on = c["y_on"] if gt else c["onset"]; segs = nd.segs_of(on.astype(np.float32)); v = []
    for a, b in segs:  # same rule as analyze_note_voting.vote; no active frame -> the (negative) frame decision stays
        act = p[:, a:b].max(0) >= B.FR_TH; v.append(p[:, a:b][:, act].mean(1) if act.any() else p[:, a])
    it = {"x": c["feat"], "segs": np.array(segs, np.int64).reshape(-1, 2), "v": np.array(v, np.float32).reshape(-1, len(p))}
    if gt:
        it["y"] = c["y"][:, it["segs"][:, 0]].T.astype(np.float32)
    else:
        it.update(p=p, onset=c["onset"].astype(np.float32), ref=[nd.rising(c["y_on"] > 0)[c["y"][k][nd.rising(c["y_on"] > 0)] > 0] for k in range(len(p))])
    return it


def collate(items):
    x, segs, off = [], [], 0
    for it in items:
        s = it["segs"]; segs.append(np.c_[s + off, np.full(len(s), off)]); x.append(it["x"]); off += len(it["x"])
    f = lambda k: torch.from_numpy(np.concatenate([it[k] for it in items])).to(DEV)
    return torch.from_numpy(np.concatenate(x)).to(DEV).float(), torch.from_numpy(np.concatenate(segs)).to(DEV), f("v"), f


@torch.no_grad()
def predict(model, items):
    """Per chunk: the frame output with the note probabilities written on the first frames of each predicted note."""
    model.eval(); out = []
    for i in range(0, len(items), BATCH):
        b = items[i:i + BATCH]; n = [len(it["segs"]) for it in b]
        if sum(n):
            x, segs, v, _ = collate(b); q = torch.sigmoid(model(x, segs, v)).cpu().numpy()
        else:
            q = np.zeros((0, len(b[0]["p"])), np.float32)
        out += [nd.write(it["p"], it["segs"], z, "onset") for it, z in zip(b, np.split(q, np.cumsum(n)[:-1]))]
    return out


def fast_counts(it, p):
    """Same [tp, ref, est] as bootstrap_note_vs_vote.chunk_counts (checked in main); 50 ms = 3 frames at 75 Hz."""
    st = nd.rising(it["onset"] > B.ON_TH); r = np.zeros((len(p), 3), np.int64)
    for c in range(len(p)):
        e, g = st[p[c, st] > B.FR_TH], it["ref"][c]; i = j = tp = 0
        while i < len(e) and j < len(g):
            if abs(e[i] - g[j]) <= 3:
                tp += 1; i += 1; j += 1
            elif e[i] < g[j]:
                i += 1
            else:
                j += 1
        r[c] = tp, len(g), len(e)
    return r


def slow_counts(ch, P):
    return np.stack([B.chunk_counts(p, c["y"], c["onset"], c["y_on"]) for c, p in zip(ch, P)])


def sub_index(names):
    return [names.index(c) for c in (nd.HUQIN_MA7 if "Normal" in names else
            ["normal", "dead", "palm_mute", "slide", "bend", "pull", "hammer", "vibrato"] if "palm_mute" in names else [n for n in names if n != "tremolo"])]


def train(a):
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    tr = [item(c, True) for c in nd.load_cache(a.run, CK, "train")]; tr = [i for i in tr if len(i["segs"])]
    vch = nd.load_cache(a.run, CK, "validation"); names = list(metrics_ipt.IPT_NAMES); sub = sub_index(names); va = [item(c, False) for c in vch]
    _, vote_c, _, _ = readout_counts(a.run, CK, "validation"); q = lambda c: {k: float(v[0]) for k, v in f1s(c.sum(0)[None], sub).items()}
    vt, yt = (np.concatenate([i[k] for i in tr]) for k in ("v", "y")); tv = float(((vt > 0.5) == (yt > 0.5)).all(1).mean())
    print(a.run, f"{len(tr)} train chunks, {len(yt)} notes, vote exactly right on {100*tv:.1f}% of training notes; load {time.time()-t0:.0f}s", flush=True)
    done = {}
    for ctx in (True, False):
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); t1 = time.time(); data = list(tr)
        model = Correction(tr[0]["x"].shape[1], len(names), ctx=ctx).to(DEV); P0 = predict(model, va); c0 = slow_counts(vch, P0)
        assert not ctx or (c0 == vote_c).all(), "the untrained correction must equal the vote"
        assert (np.stack([fast_counts(i, p) for i, p in zip(va, P0)]) == c0).all(), "fast_counts differs from the metric"
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        lossf = nn.BCEWithLogitsLoss(); best = None; hist = []
        for ep in range(a.epochs):
            model.train(); random.shuffle(data); ls = []
            for i in range(0, len(data), BATCH):
                x, segs, v, f = collate(data[i:i + BATCH]); loss = lossf(model(x, segs, v), f("y"))
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); ls.append(loss.item())
            sch.step(); m = q(np.stack([fast_counts(i, p) for i, p in zip(va, predict(model, va))])); hist.append([float(np.mean(ls)), m]); assert np.isfinite(hist[-1][0])
            if best is None or m["MA"] > best["val"]["MA"]:
                best = {"epoch": ep, "val": m}; sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(sd); c = slow_counts(vch, predict(model, va)); assert abs(q(c)["MA"] - best["val"]["MA"]) < 1e-9
        best.update(vote_val=q(vote_c), run=a.run, seed=a.seed, classes=names, train_vote_exact=tv, hist=hist, sec=time.time() - t1); done["" if ctx else "_nh"] = (best, sd)
        print("best epoch", best["epoch"], "| validation MI/MA/sub: vote", *(f"{100*best['vote_val'][k]:.1f}" for k in ("MI", "MA", "SUB")),
              "correction" if ctx else "NoteHead", *(f"{100*best['val'][k]:.1f}" for k in ("MI", "MA", "SUB")), f"| {best['sec']:.0f}s", flush=True)
    for k in ("_nh", ""):  # <out>.json last: it marks the job as finished
        torch.save(done[k][1], f"{out}{k}.pt"); Path(f"{out}{k}.json").write_text(json.dumps(done[k][0], indent=1))


def tracks(ds, run, name, ch, names):
    """chunk -> recording index, recording ids, resampling group per recording"""
    if ds == "tech99":
        t = B.tech99_track_ids("test", ch); ids = [f"t{i}" for i in range(t.max() + 1)]; return t, ids, ids
    if ds == "goat":
        import soundfile as sf
        sp = json.loads((ROOT / "data/splits/goat/split_s42.json").read_text()); ids = sp["test_tracks"]; grp = [sp["song_group"][i] for i in ids]
        n = [int(np.ceil(sf.info(str(ROOT / sp["dataset_root"] / f"audio/{i}.wav")).duration / 5 - 1e-3)) for i in ids]
    elif ds in ("tech99_cv", "goat_cv"):
        from bootstrap_readout_cv_mert import n_chunks
        b = ds[:-3]; sp = json.loads((ROOT / f"data/splits/{b}/cv5_s42_{name.split('_')[1]}.json").read_text()); ids = sp["test_tracks"]
        ids = sorted(ids, key=lambda t: t + ".flac") if b == "tech99" else ids; n = [n_chunks(b, i) for i in ids]; grp = [sp["song_group"][i] for i in ids] if b == "goat" else ids
    else:
        from bootstrap_readout_cv_mert import n_chunks
        sp = "huqin_piece_split_s42" if ds == "huqin_fixed" else f"cv5_s42_{name.split('_')[1]}"
        ids = json.loads((ROOT / f"data/splits/huqin/{sp}.json").read_text())["test_tracks"]
        n = [n_chunks("huqin", i) for i in ids]; grp = [i.split("/")[1].rsplit("-part", 1)[0] for i in ids]
    assert sum(n) == len(ch), (run, sum(n), len(ch)); return np.repeat(np.arange(len(ids)), n), ids, grp


def pooled(ds):
    return ds == "huqin" or ds.endswith("_cv")  # the 5 test folds together


def boot(d, o):
    lo, hi = np.percentile(d, [2.5, 97.5]); return {"diff": float(o), "ci95": [float(lo), float(hi)], "p_two_sided": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))}


def test(a):
    H = Path(a.heads); J = {d: v for d, v in jobs(a.set).items() if not a.only or d in a.only}; miss = [n for v in J.values() for _, n, _ in v if not ((H / f"{n}.pt").exists() and (H / f"{n}_nh.pt").exists())]
    assert not miss, f"missing heads: {miss}"; assert not Path(a.out).exists(), "the test runs once"
    M = ("frame", "vote", "note_head", "correction"); PAIRS = (("correction", "vote"), ("correction", "frame"), ("vote", "frame"), ("correction", "note_head"), ("note_head", "vote"), ("note_head", "frame")); res = {"n_boot": a.n, "datasets": {}}; draws = {}
    for di, (ds, js) in enumerate(J.items()):
        X = {m: [] for m in M}; groups = None
        for run, name, _ in js:
            fr, vo, names, ch = readout_counts(run, CK, "test"); meta = json.loads((H / f"{name}.json").read_text()); assert meta["run"] == run and meta["classes"] == names
            its = [item(c, False) for c in ch]; new = {}
            for k in ("_nh", ""):
                model = Correction(ch[0]["feat"].shape[1], len(names), ctx=not k).to(DEV); model.load_state_dict(torch.load(H / f"{name}{k}.pt", map_location=DEV)); new[k] = slow_counts(ch, predict(model, its))
            t, ids, grp = tracks(ds, run, name, ch, names)
            for m, x in zip(M, (fr, vo, new["_nh"], new[""])):
                X[m].append(np.stack([x[t == i].sum(0) for i in range(len(ids))]))
            groups = (groups or []) + grp if pooled(ds) else grp
            print("counted", name, flush=True)
        X = {m: (np.concatenate(x)[None] if pooled(ds) else np.stack(x)) for m, x in X.items()}  # [seed, recording, class, 3]
        sub = sub_index(names); g = np.unique(groups, return_inverse=True)[1]; n = g.max() + 1; assert len(g) == X["vote"].shape[1]
        w = np.stack([np.bincount(r, minlength=n) for r in np.random.default_rng(di).integers(0, n, size=(a.n, n))])[:, g]
        ob = {m: f1s(x.sum(1), sub) for m, x in X.items()}; bs = {m: f1s(np.einsum("bt,stcm->bscm", w, x), sub) for m, x in X.items()}; R = {"n_recordings": len(g), "n_units": int(n), "methods": {}, "pairs": {}}
        for m, x in X.items():
            c = x.sum(1); s = c.sum(1); R["methods"][m] = {**{k: v.tolist() for k, v in ob[m].items()}, "P": (s[:, 0] / s[:, 2]).tolist(), "R": (s[:, 0] / s[:, 1]).tolist(),
                "per_class_f1": dict(zip(names, (2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)).mean(0).tolist()))}
            print(ds, m, {k: round(100 * float(np.mean(v)), 1) for k, v in R["methods"][m].items() if k != "per_class_f1"}, {k: round(100 * v, 1) for k, v in R["methods"][m]["per_class_f1"].items()})
        for x, y in PAIRS:
            for k in ("MI", "MA", "SUB"):
                d = (bs[x][k] - bs[y][k]).mean(1); r = R["pairs"][f"{x}-{y}:{k}"] = boot(d, (ob[x][k] - ob[y][k]).mean()); draws.setdefault(f"{x}-{y}:{k}", []).append((d, r["diff"])) if ds != "huqin_fixed" else None
                print(f"  {ds} {x}-{y} {k}: {100*r['diff']:+.2f} [{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}] p {r['p_two_sided']:.4f}", flush=True)
        res["datasets"][ds] = R
    if a.set == "cv":
        return Path(a.out).write_text(json.dumps(res, indent=1))
    res["mean"] = {k: boot(np.mean([d for d, _ in v], 0), np.mean([o for _, o in v])) for k, v in draws.items()}
    for k, r in res["mean"].items():
        print(f"mean of 3 {k}: {100*r['diff']:+.2f} [{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}] p {r['p_two_sided']:.4f}")
    per = [R["pairs"]["correction-vote:SUB"] for ds, R in res["datasets"].items() if ds != "huqin_fixed"]; assert len(per) == 3
    res["passed"] = bool(res["mean"]["correction-vote:SUB"]["ci95"][0] > 0 and sum(r["diff"] > 0 for r in per) >= 2 and not any(r["diff"] < 0 and r["p_two_sided"] < 0.05 for r in per))
    print("PASSED" if res["passed"] else "NOT PASSED"); Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("train"); p.add_argument("--run", required=True); p.add_argument("--seed", type=int, required=True); p.add_argument("--out", required=True); p.add_argument("--epochs", type=int, default=40)
    p = sp.add_parser("test"); p.add_argument("--heads", required=True); p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=10000); p.add_argument("--set", default="main"); p.add_argument("--only", nargs="+")
    sp.add_parser("jobs").add_argument("--set", default="main"); a = ap.parse_args(); torch.set_num_threads(4)
    if a.cmd == "jobs":
        print("\n".join(" ".join(map(str, j)) for v in jobs(a.set).values() for j in v))
    else:
        {"train": train, "test": test}[a.cmd](a)
