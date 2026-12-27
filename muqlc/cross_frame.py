"""MuQ-LC read out frame by frame at its own onsets (experiments/plan_1228_cross_readout.md). No training.

    MUQLC_DATASET=goat python muqlc/cross_frame.py --root runs/goat/muqlc[=split json] --seed 42 --out x.json [--split test]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from bootstrap_note import counts, scores  # noqa: E402
from common import CLASS_NAMES, NUM_CLASSES, SUB_NAME, load_split  # noqa: E402
from note_head import cand_segments, decide, tune_eta, vote_probs  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--seed", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--out", required=True)
a = ap.parse_args(); root, _, sp = a.root.partition("=")
if sp:
    common.SPLIT_JSON = sp
run = Path(root) / f"onset_s{a.seed}"; prm = json.loads((run / "decoder.json").read_text()); cb = json.loads((run / f"note_head_s{a.seed}" / "combo.json").read_text()); D = {}
for s in {"validation", a.split}:
    recs = load_split(s); cache = pickle.load(open(run / "cache" / f"{s}.pkl", "rb")); pred = pickle.load(open(run / f"pred_{s}.pkl", "rb"))
    assert [r.id for r in recs] == [c["id"] for c in cache]; it = []
    for k, (r, c) in enumerate(zip(recs, cache)):
        taus, segs = cand_segments(pred["r"][k], r.n_frames, prm); p = np.asarray(c["p"][:r.n_frames], np.float32)
        at = [p[np.minimum(segs[:, 0] + d, r.n_frames - 1)] if len(segs) else np.zeros((0, NUM_CLASSES), np.float32) for d in range(3)]  # 0, 40, 80 ms after the onset
        it.append((taus, segs, at, vote_probs(p, segs).astype(np.float32), r.n_frames))
    D[s] = (recs, it, pred["events"]); del cache
V, (recs, it, dec) = D["validation"], D[a.split]; refs = [r.onsets for r in V[0]]
tuned = [tune_eta([(t, g, f[d], n) for t, g, f, _, n in V[1]], refs) for d in range(3)]; d = int(np.argmax([v for _, v in tuned])); eta, val = tuned[d]
half = [0.5] * NUM_CLASSES; E = {"frame_tuned": (lambda i: i[2][d], eta), "frame_fixed": (lambda i: i[2][0], half), "vote_tuned": (lambda i: i[3], cb["vote"]["eta"]), "vote_fixed": (lambda i: i[3], half)}
out = {m: np.stack([counts(r.onsets, decide(i[0], i[1], j(i), e, i[4])) for r, i in zip(recs, it)]) for m, (j, e) in E.items()}
out["rule_tuned"] = np.stack([counts(r.onsets, d) for r, d in zip(recs, dec)])
assert abs(scores(out["vote_tuned"].sum(0))["MA"] - cb["vote"][a.split]["macro_f1"]) < 1e-3, "vote not reproduced"
Path(a.out).write_text(json.dumps({"model": "B", "run": str(run), "split": a.split, "classes": list(CLASS_NAMES), "tracks": [r.id for r in recs], "params": {"frame": {"eta": eta, "val_ma": val, "delay_ms": 40 * d}},
                                   "counts": {k: x.astype(int).tolist() for k, x in out.items()}}))
print(run, {k: "%.1f / %.1f / %.1f" % tuple(100 * scores(x.sum(0))[q] for q in ("MI", "MA", SUB_NAME)) for k, x in out.items()}, "frame delay", 40 * d, flush=True)
