#!/usr/bin/env python
"""Main claim: note-level readout vs frame-wise readout, MERT, paired track-level bootstrap (no training).

vote - frame     same baseline model, only the readout changes (primary: isolates the readout)
note - frame     NoteHead model (note_or) vs baseline model
Uses the per-chunk counting and track mapping of bootstrap_note_vs_vote.py; two-sided p, 10000 resamples.
    python scripts/bootstrap_readout.py --pairs_from experiments/analysis/bootstrap_note_vs_vote_huqin_5seed_test.json --split test --out x.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bootstrap_note_vs_vote as B  # noqa: E402
import note_decode_exp as nd  # noqa: E402


def f1s(c, sub):  # [..., C, 3]
    d = c[..., 1] + c[..., 2]; f = np.where(d > 0, 2 * c[..., 0] / np.maximum(d, 1), 0.0)
    return {"MI": 2 * c[..., 0].sum(-1) / np.maximum(d.sum(-1), 1), "MA": f.mean(-1), "SUB": f[..., sub].mean(-1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_from", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=10000); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C, tid = {"frame": [], "vote": [], "note": []}, None
    for spec in json.loads(Path(a.pairs_from).read_text())["pairs"]:
        s, br, bk, nr, nk = spec.split(":")
        v, n, names, chunks = B.method_counts(br, bk, nr, nk, a.split)
        fr = np.stack([B.chunk_counts(b["ipt"], b["y"], b["onset"], b["y_on"]) for b in nd.load_cache(br, bk, a.split)])
        if tid is None:
            tid = B.track_ids_of_chunks(a.split, len(v), names, chunks); T = tid.max() + 1
            sub = [names.index(c) for c in (nd.HUQIN_MA7 if "Normal" in names else [x for x in names if x != "tremolo"])]
        for k, x in (("frame", fr), ("vote", v), ("note", n)):
            C[k].append(np.stack([x[tid == t].sum(0) for t in range(T)]))
    C = {k: np.stack(x) for k, x in C.items()}  # [seed, track, C, 3]
    w = np.stack([np.bincount(r, minlength=T) for r in np.random.default_rng(0).integers(0, T, size=(a.n, T))])
    obs = {k: f1s(x.sum(1), sub) for k, x in C.items()}; bs = {k: f1s(np.einsum("bt,stcm->bscm", w, x), sub) for k, x in C.items()}
    res = {"split": a.split, "n_tracks": int(T), "per_seed": {k: {m: v.tolist() for m, v in o.items()} for k, o in obs.items()}, "pairs": {}}
    for x, y in (("vote", "frame"), ("note", "frame")):
        for m in ("MI", "MA", "SUB"):
            d = (bs[x][m] - bs[y][m]).mean(1); o = (obs[x][m] - obs[y][m])
            lo, hi = np.percentile(d, [2.5, 97.5]); p = min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            res["pairs"][f"{x}-{y}:{m}"] = {"diff": float(o.mean()), "ci95": [float(lo), float(hi)], "p_two_sided": float(p), "seeds_positive": int((o > 0).sum())}
            print(f"{a.split} {x}-{y} {m}: {100*o.mean():+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] p {p:.4f} seeds>0 {(o>0).sum()}/{len(o)}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
