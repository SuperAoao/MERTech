"""NoteHead variants built from the limits of voting (experiments/plan_1227_notehead_ctx.md). VALIDATION ONLY.

Frozen MuQ-LC features, same training as muqlc/note_head.py. Test data is never loaded.
    MUQLC_DATASET=goat python muqlc/note_head_ctx.py --roots runs/goat/muqlc --out runs/nh_ctx/goat
    MUQLC_DATASET=eg MUQLC_SPLIT=<fold0.json> python muqlc/note_head_ctx.py --roots <fold root>=<split json> ... --out runs/nh_ctx/eg
Output: <out>/<root index>_s<seed>_<variant>.json (per-class [tp, n_ref, n_est] on validation). Resumable.
"""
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
import common  # noqa: E402
from common import NUM_CLASSES, event_f1, load_split, sub_ma  # noqa: E402
from note_head import NoteHead, cand_segments, decide, frame_feats, gt_notes, tune_eta, vote_probs  # noqa: E402

VARIANTS = {"base": (0, 0, 0), "nb": (1, 0, 0), "loc": (0, 1, 0), "all": (1, 1, 0), "all_res": (1, 1, 1)}


class CtxHead(NoteHead):
    def __init__(self, d, n_cls, nb, loc, res, hidden=256, dropout=0.1):
        super().__init__(d, n_cls, hidden, dropout)
        self.nb, self.loc, self.res = nb, loc, res
        if nb or loc:
            n = 3 * hidden + 1; n = n * (2 if nb else 1) + (1 if nb else 0) + (2 * hidden if loc else 0)
            self.classifier = nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_cls))
        if res:
            nn.init.zeros_(self.classifier[-1].weight); nn.init.zeros_(self.classifier[-1].bias)

    def forward(self, x, segs, vote):
        h = self.proj(x); L = int((segs[:, 1] - segs[:, 0]).max())
        idx = segs[:, :1] + torch.arange(L, device=x.device)[None]; mask = idx < segs[:, 1:2]
        hs = h[idx.clamp(max=len(h) - 1)]; m = mask.unsqueeze(-1).float(); lens = m.sum(1).clamp(min=1)
        sc = self.att_v(torch.tanh(self.att_w(hs))).squeeze(-1).masked_fill(~mask, float("-inf"))
        cur = torch.cat([(torch.softmax(sc, 1).unsqueeze(-1) * hs).sum(1), (hs * m).sum(1) / lens,
                         hs.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values, torch.log(lens)], -1)
        f = [cur]
        if self.nb:
            none = torch.zeros(len(cur), 1, device=x.device); none[0] = 1
            f += [torch.cat([torch.zeros_like(cur[:1]), cur[:-1]]), none]
        if self.loc:
            f.append((hs * m)[:, :4].sum(1) / m[:, :4].sum(1).clamp(min=1))
            b = segs[:, :1] - torch.arange(1, 4, device=x.device)[None]; bm = (b >= 0).unsqueeze(-1).float()
            f.append((h[b.clamp(min=0)] * bm).sum(1) / bm.sum(1).clamp(min=1))
        z = self.classifier(torch.cat(f, -1))
        return z + torch.logit(vote.clamp(0.01, 0.99)) if self.res else z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 3407, 2026, 2027])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS)); ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(2)
    T = lambda v: torch.from_numpy(v).to(dev)
    for ri, job in enumerate(a.roots):
        root, _, sp = job.partition("=")
        if sp:
            common.SPLIT_JSON = sp
        for s in a.seeds:
            todo = [v for v in a.variants if not (out / f"{ri}_s{s}_{v}.json").exists()]
            if not todo:
                continue
            run = Path(root) / f"onset_s{s}"; prm = json.loads((run / "decoder.json").read_text()); data = {}
            for sl in ("train", "validation"):
                recs = load_split(sl); cache = pickle.load(open(run / "cache" / f"{sl}.pkl", "rb"))
                assert [r.id for r in recs] == [c["id"] for c in cache]
                pred = pickle.load(open(run / f"pred_{sl}.pkl", "rb")) if sl == "validation" else None; items = []
                for k, (r, c) in enumerate(zip(recs, cache)):
                    p = c["p"][:r.n_frames]; it = {"x": frame_feats(c, r.n_frames), "refs": r.onsets, "n": r.n_frames}
                    if pred is None:
                        it["segs"], it["y"] = gt_notes(r)
                    else:
                        it["taus"], it["segs"] = cand_segments(pred["r"][k], r.n_frames, prm)
                    it["v"] = vote_probs(p, it["segs"]).astype(np.float32); items.append(it)
                del cache; data[sl] = items
            refs = [i["refs"] for i in data["validation"]]
            for v in todo:
                random.seed(s); np.random.seed(s); torch.manual_seed(s); t0 = time.time()
                model = CtxHead(data["train"][0]["x"].shape[1], NUM_CLASSES, *VARIANTS[v]).to(dev)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs); lossf = nn.BCEWithLogitsLoss(); best = None
                for ep in range(a.epochs):
                    model.train(); order = list(range(len(data["train"]))); random.shuffle(order)
                    for k in order:
                        it = data["train"][k]
                        if len(it["segs"]):
                            loss = lossf(model(T(it["x"]).float(), T(it["segs"]), T(it["v"])), T(it["y"]))
                            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                    sch.step(); model.eval(); cands = []
                    with torch.no_grad():
                        for i in data["validation"]:
                            pr = torch.sigmoid(model(T(i["x"]).float(), T(i["segs"]), T(i["v"]))).cpu().numpy() \
                                if len(i["segs"]) else np.zeros((0, NUM_CLASSES), np.float32)
                            cands.append((i["taus"], i["segs"], pr, i["n"]))
                    eta, _ = tune_eta(cands, refs)
                    mv = event_f1(refs, [decide(t, g, q, eta, n) for t, g, q, n in cands])
                    if best is None or mv["macro_f1"] > best["val"]["macro_f1"]:
                        best = {"epoch": ep, "eta": eta, "val": mv, "sub_ma": sub_ma(mv)}
                        torch.save(model.state_dict(), out / f"{ri}_s{s}_{v}.pt")
                old = json.loads((run / f"note_head_s{s}" / "result.json").read_text())
                best.update(old_note_head=old["note_head"]["validation"], old_vote=old["vote"]["validation"], sec=time.time() - t0)
                (out / f"{ri}_s{s}_{v}.json").write_text(json.dumps(best))
                print(root, s, v, "ep", best["epoch"], "MI %.1f sub %.1f | old nh sub %.1f vote sub %.1f | %ds" % (
                    100 * best["val"]["micro_f1"], 100 * best["sub_ma"], 100 * old["note_head"]["validation"]["ma_t"],
                    100 * old["vote"]["validation"]["ma_t"], best["sec"]), flush=True)


if __name__ == "__main__":
    main()
