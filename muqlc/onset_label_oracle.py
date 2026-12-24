"""Onset vs class-decision errors on MuQ-LC runs (counterpart of scripts/onset_label_oracle.py; no training).

decoder / vote / note_head are scored with their own onset candidates and with the reference onset times as candidates
(class thresholds unchanged, tuned on validation with predicted candidates). oracle_label: predicted candidates matched
one-to-one (<= 50 ms) to reference onset times, given exactly the reference classes, unmatched ones dropped.

    python muqlc/onset_label_oracle.py --root runs/muqlc_nms80/huqin --out x.json
    python muqlc/onset_label_oracle.py --cv <fold root>=<split json> ... --out x.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import decode as D  # noqa: E402
from bootstrap_note import counts, scores  # noqa: E402
from common import CLASS_NAMES, NUM_CLASSES, load_split  # noqa: E402
from note_head import NoteHead, cand_segments, decide, frame_feats, note_probs, segments, t2f, vote_probs  # noqa: E402


def oracle(taus, onsets):
    ref = {}
    for t, c in onsets:
        ref.setdefault(round(t, 3), set()).add(c)
    rt = sorted(ref); used, done, out = set(), set(), []
    for d, i, j in sorted((abs(a - b), i, j) for i, a in enumerate(taus) for j, b in enumerate(rt) if abs(a - b) <= 0.05):
        if i not in done and j not in used:
            done.add(i); used.add(j); out += [(float(taus[i]), c) for c in ref[rt[j]]]
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root"); ap.add_argument("--cv", nargs="+"); ap.add_argument("--split", default="test")
    ap.add_argument("--seeds", nargs="+", default=["42", "123", "3407", "2026", "2027"]); ap.add_argument("--out", required=True)
    ap.add_argument("--paired", action="store_true", help="with --cv: encoder seed = NoteHead seed")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tot = {s: {} for s in a.seeds}
    for job in (a.cv or [a.root]):
        root, _, sp = job.partition("=")
        if sp:
            common.SPLIT_JSON = sp
        recs = load_split(a.split); feats = {}
        for s in a.seeds:
            e = 42 if a.cv and not a.paired else s
            run = Path(root) / f"onset_s{e}"; hd = run / f"note_head_s{s}"
            if e not in feats:
                cache = pickle.load(open(run / "cache" / f"{a.split}.pkl", "rb"))
                assert [c["id"] for c in cache] == [r.id for r in recs]
                feats = {e: [(frame_feats(c, r.n_frames), c["p"][:r.n_frames]) for r, c in zip(recs, cache)]}
            prm = json.loads((run / "decoder.json").read_text()); cb = json.loads((hd / "combo.json").read_text())
            pred = pickle.load(open(run / f"pred_{a.split}.pkl", "rb"))
            m = NoteHead(feats[e][0][0].shape[-1], NUM_CLASSES).to(dev)
            m.load_state_dict(torch.load(hd / "best.pt", map_location=dev)); m.eval()
            T = tot[s]; add = lambda k, r, est: T.__setitem__(k, T.get(k, 0) + counts(r.onsets, est))
            for k, (r, (x, p)) in enumerate(zip(recs, feats[e])):
                tp, sgp = cand_segments(pred["r"][k], r.n_frames, prm)
                tr = np.array(sorted({t for t, _ in r.onsets})); sgr = segments([t2f(t) for t in tr], r.n_frames)
                for src, taus, segs in (("pred", tp, sgp), ("ref", tr, sgr)):
                    ap_, am_ = D.class_scores(p, taus, prm["dplus_ms"] / 1000, prm["dminus_ms"] / 1000)
                    add(f"decoder/{src}", r, D.accept(taus, ap_, am_, prm["eta"]))
                    add(f"vote/{src}", r, decide(taus, segs, vote_probs(p, segs), cb["vote"]["eta"], r.n_frames))
                    add(f"note_head/{src}", r, decide(taus, segs, note_probs(m, x, segs, dev), cb["note_head"]["eta"], r.n_frames))
                add("oracle_label", r, oracle(tp, r.onsets))
    res = {}
    for s, T in tot.items():
        res[s] = {}
        for k, c in T.items():
            t = c.sum(0); d = c[:, 1] + c[:, 2]
            res[s][k] = {**{q: float(v) for q, v in scores(c).items()}, "P": t[0] / max(t[2], 1), "R": t[0] / t[1],
                         "per_class_f1": dict(zip(CLASS_NAMES, np.where(d > 0, 2 * c[:, 0] / np.maximum(d, 1), 0).tolist()))}
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    ks = [q for q in next(iter(res.values()))["decoder/pred"] if q != "per_class_f1"]
    for k in next(iter(res.values())):
        g = lambda q: 100 * np.array([res[s][k][q] for s in a.seeds])
        pc = 100 * np.mean([list(res[s][k]["per_class_f1"].values()) for s in a.seeds], 0)
        print(f"{k:15s}", " ".join(f"{q} {g(q).mean():.1f}±{g(q).std(ddof=1):.1f}" for q in ks), pc.round(1))


if __name__ == "__main__":
    main()
