"""Paired track-level bootstrap on MuQ-LC runs: decoder rules / vote / NoteHead / combination.

Rebuilds the event estimates of note_head.py and note_combo.py from saved weights and the thresholds stored in
combo.json (tuned on validation; nothing is tuned here), counts per-recording TP / #ref / #est, and resamples
recordings with replacement. The same resample is used for every seed; statistic = seed-mean F1 difference.

    python muqlc/bootstrap_note.py --split test --out experiments/analysis/bootstrap_muqlc_5seed_test.json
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
from common import CLASS_NAMES, NUM_CLASSES, SUB_CLASSES, SUB_NAME, load_split, match_count  # noqa: E402
from note_head import NoteHead, cand_segments, decide, frame_feats, note_probs, vote_probs  # noqa: E402

METHODS = ("decoder", "vote", "note_head", "combo")
PAIRS = (("note_head", "decoder"), ("vote", "decoder"), ("note_head", "vote"), ("combo", "vote"))


def counts(refs, ests):
    out = np.zeros((NUM_CLASSES, 3))
    for c in range(NUM_CLASSES):
        r = sorted(t for t, k in refs if k == c); e = sorted(t for t, k in ests if k == c)
        out[c] = match_count(r, e, 0.05), len(r), len(e)
    return out


def scores(cnt):  # [..., C, 3] -> MI, MA, MA-T
    den = cnt[..., 1] + cnt[..., 2]
    f = np.where(den > 0, 2 * cnt[..., 0] / np.maximum(den, 1), 0.0)
    keep = [CLASS_NAMES.index(c) for c in SUB_CLASSES]
    return {"MI": 2 * cnt[..., 0].sum(-1) / np.maximum(den.sum(-1), 1), "MA": f.mean(-1), SUB_NAME: f[..., keep].mean(-1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs/guzheng/muqlc_repro")
    ap.add_argument("--seeds", nargs="+", default=["42", "123", "3407", "2026", "2027"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv", nargs="+", default=None, metavar="FOLD=SPLIT_JSON",
                    help="cross-validation: <fold root>=<split json> per fold; tracks of all folds are pooled. "
                         "Runs are <fold root>/onset_s42/note_head_s<seed> (one encoder, several NoteHead seeds)")
    ap.add_argument("--paired", action="store_true", help="with --cv: encoder seed = NoteHead seed (onset_s<s>/note_head_s<s>)")
    ap.add_argument("--piece", action="store_true", help="HuQin: resample pieces (all parts / instrument versions together) instead of recordings; GOAT: songs")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    C = {m: [] for m in METHODS}
    jobs = [f.split("=") for f in a.cv] if a.cv else [(a.root, None)]
    folds = []
    for root, sp in jobs:
        if sp:
            common.SPLIT_JSON = sp
        folds.append((root, load_split(a.split)))
    all_ids = [r.id for _, rs in folds for r in rs]
    assert len(set(all_ids)) == len(all_ids)
    for s in a.seeds:
      fold_counts = {m: [] for m in METHODS}
      for root, recs in folds:
        run = Path(root) / f"onset_s{42 if a.cv and not a.paired else s}"; hd = run / f"note_head_s{s}"
        prm = json.loads((run / "decoder.json").read_text()); cb = json.loads((hd / "combo.json").read_text())
        cache = pickle.load(open(run / "cache" / f"{a.split}.pkl", "rb"))
        pred = pickle.load(open(run / f"pred_{a.split}.pkl", "rb"))
        assert [r.id for r in recs] == [c["id"] for c in cache]
        model = NoteHead(cache[0]["wins"][0][2].shape[-1], NUM_CLASSES).to(dev)
        model.load_state_dict(torch.load(hd / "best.pt", map_location=dev)); model.eval()
        per = {m: [] for m in METHODS}
        for k, (r, c) in enumerate(zip(recs, cache)):
            taus, segs = cand_segments(pred["r"][k], r.n_frames, prm)
            pn = note_probs(model, frame_feats(c, r.n_frames), segs, dev); pv = vote_probs(c["p"][:r.n_frames], segs)
            per["decoder"].append(counts(r.onsets, pred["events"][k]))
            for m in METHODS[1:]:
                w = cb[m]["w"]
                per[m].append(counts(r.onsets, decide(taus, segs, w * pn + (1 - w) * pv, cb[m]["eta"], r.n_frames)))
        for m in METHODS:
            fold_counts[m].append(np.stack(per[m]))
            if m != "decoder":  # must reproduce the stored result
                assert abs(scores(fold_counts[m][-1].sum(0))["MA"] - cb[m][a.split]["macro_f1"]) < 1e-9, (s, m)
      for m in METHODS:
          C[m].append(np.concatenate(fold_counts[m]))
    T = len(all_ids); rng = np.random.default_rng(0)
    song = json.loads(Path(common.SPLIT_JSON).read_text()).get("song_group") if a.piece else None
    name = (lambda t: song[t]) if song else (lambda t: t.split("/")[1].rsplit("-part", 1)[0])
    g = np.unique([name(t) for t in all_ids], return_inverse=True)[1] if a.piece else np.arange(T)
    G = int(g.max()) + 1
    w = np.stack([np.bincount(r, minlength=G) for r in rng.integers(0, G, size=(a.n, G))])[:, g]
    obs = {m: scores(np.stack(C[m]).sum(1)) for m in METHODS}
    bs = {m: scores(np.einsum("bt,stcm->bscm", w, np.stack(C[m]))) for m in METHODS}
    res = {"unit": "piece" if a.piece else "track", "n_units": G, "split": a.split, "n_tracks": T, "n_boot": a.n, "seeds": a.seeds,
           "per_seed": {m: {k: v.tolist() for k, v in obs[m].items()} for m in METHODS}, "per_class_f1": {m: {c: float(np.mean([2 * x[:, i, 0].sum() / max(x[:, i, 1:].sum(), 1) for x in C[m]]))
                               for i, c in enumerate(CLASS_NAMES)} for m in METHODS},
           "precision_recall_micro": {m: [float(np.mean([x[..., 0].sum() / max(x[..., 2].sum(), 1) for x in C[m]])),
                                          float(np.mean([x[..., 0].sum() / max(x[..., 1].sum(), 1) for x in C[m]]))]
                                      for m in METHODS},
           "tracks": all_ids, "pairs": {}}
    for x, y in PAIRS:
        for k in ("MI", "MA", SUB_NAME):
            d = (bs[x][k] - bs[y][k]).mean(1); o = float((obs[x][k] - obs[y][k]).mean())
            lo, hi = np.percentile(d, [2.5, 97.5]); p2 = float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            res["pairs"][f"{x}-{y}:{k}"] = {"diff": o, "ci95": [float(lo), float(hi)], "p_two_sided": p2}
            print(f"{a.split} {x}-{y} {k}: {100*o:+.2f} CI [{100*lo:+.2f}, {100*hi:+.2f}] p2 {p2:.4f}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
