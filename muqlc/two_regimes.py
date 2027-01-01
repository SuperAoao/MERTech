"""MuQ-LC: frame-wise (onset frame), NoteHead and correction head at 0.5 and with validation-tuned class thresholds (experiments/plan_0102_two_regimes.md).

    MUQLC_DATASET=goat python muqlc/two_regimes.py --root runs/goat/muqlc --heads runs/nh_ctx/goat --seed 42 --old runs/cross_readout/B_goat_s42.json --out x.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_note import counts, scores  # noqa: E402
from common import CLASS_NAMES, NUM_CLASSES, SUB_NAME, load_split  # noqa: E402
from note_head import NoteHead, cand_segments, decide, frame_feats, note_probs, tune_eta, vote_probs  # noqa: E402
from note_head_ctx import VARIANTS, CtxHead  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("root", "heads", "seed", "old", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(2)
run = Path(a.root) / f"onset_s{a.seed}"; hd = run / f"note_head_s{a.seed}"; prm = json.loads((run / "decoder.json").read_text()); cb = json.loads((hd / "combo.json").read_text())
nj = json.loads((Path(a.heads) / f"0_s{a.seed}_all_res.json").read_text()); old = json.loads(Path(a.old).read_text()); assert old["run"] == str(run) and old["split"] == "test"
M = ("frame", "vote", "note_head", "correction"); D = {}; nh = None
for s in ("validation", "test"):
    recs = load_split(s); cache = pickle.load(open(run / "cache" / f"{s}.pkl", "rb")); pred = pickle.load(open(run / f"pred_{s}.pkl", "rb")); assert [r.id for r in recs] == [c["id"] for c in cache]
    if nh is None:
        d = cache[0]["wins"][0][2].shape[-1]; nh = NoteHead(d, NUM_CLASSES).to(dev); nh.load_state_dict(torch.load(hd / "best.pt", map_location=dev)); nh.eval()
        cr = CtxHead(d, NUM_CLASSES, *VARIANTS["all_res"]).to(dev); cr.load_state_dict(torch.load(Path(a.heads) / f"0_s{a.seed}_all_res.pt", map_location=dev)); cr.eval()
    it = []
    for k, (r, c) in enumerate(zip(recs, cache)):
        taus, segs = cand_segments(pred["r"][k], r.n_frames, prm); p = np.asarray(c["p"][:r.n_frames], np.float32); e = np.zeros((0, NUM_CLASSES), np.float32)
        q = {"frame": p[segs[:, 0]] if len(segs) else e, "vote": vote_probs(c["p"][:r.n_frames], segs).astype(np.float32)}
        if s == "test":
            x = frame_feats(c, r.n_frames); q["note_head"] = note_probs(nh, x, segs, dev)
            with torch.no_grad():
                q["correction"] = torch.sigmoid(cr(torch.from_numpy(x).to(dev).float(), torch.from_numpy(segs).to(dev), torch.from_numpy(q["vote"]).to(dev))).cpu().numpy() if len(segs) else e
        it.append((taus, segs, q, r.n_frames))
    D[s] = (recs, it); del cache
V = D["validation"]; eta_f, val = tune_eta([(t, g, q["frame"], n) for t, g, q, n in V[1]], [r.onsets for r in V[0]])
E = {"frame": eta_f, "vote": cb["vote"]["eta"], "note_head": cb["note_head"]["eta"], "correction": nj["eta"]}; recs, it = D["test"]; half = [0.5] * NUM_CLASSES; out = {}
for m in M:
    for g, e in (("fixed", half), ("tuned", E[m])):
        out[f"{m}_{g}"] = np.stack([counts(r.onsets, decide(t, sg, q[m], e, n)) for r, (t, sg, q, n) in zip(recs, it)]).astype(int)
assert old["tracks"] == [r.id for r in recs] and old["classes"] == list(CLASS_NAMES); out["rule_tuned"] = np.array(old["counts"]["rule_tuned"])
for m in ("frame_fixed", "vote_fixed", "vote_tuned"):
    assert (out[m] == np.array(old["counts"][m])).all(), f"{m} not reproduced"
assert abs(scores(out["note_head_tuned"].sum(0))["MA"] - cb["note_head"]["test"]["macro_f1"]) < 1e-9, "NoteHead not reproduced"
Path(a.out).write_text(json.dumps({"model": "B", "run": str(run), "split": "test", "classes": list(CLASS_NAMES), "tracks": [r.id for r in recs],
                                   "params": {**{m: {"eta": e} for m, e in E.items()}, "rule": prm, "frame_val_ma": val}, "counts": {k: x.tolist() for k, x in out.items()}}))
print("CHECKED", run, {k: "%.1f / %.1f / %.1f" % tuple(100 * scores(x.sum(0))[q] for q in ("MI", "MA", SUB_NAME)) for k, x in out.items()}, flush=True)
