#!/usr/bin/env python
"""EG-Solo 5-fold CV, MERT: event F1 pooled over the folds' test recordings, paired recording-level bootstrap.

frame / vote: baseline run (same model, only the readout differs); note: note_or run. Counting as bootstrap_note_vs_vote.py.
    python scripts/bootstrap_cv_mert.py --seeds 42 --split test --out experiments/analysis/bootstrap_cv_mert_eg_test.json
Needs note_cache of every run (scripts/note_cache.py). Folds with a missing cache are an error, never skipped.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import bootstrap_note_vs_vote as B  # noqa: E402
import note_decode_exp as nd  # noqa: E402
from bootstrap_readout import f1s  # noqa: E402
SUB = ["normal", "slide", "bend", "trill", "mute", "pull", "hammer"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--split", default="test"); ap.add_argument("--n", type=int, default=10000); ap.add_argument("--out", required=True)
    a = ap.parse_args(); C = {"frame": [], "vote": [], "note": []}; ids = []
    for s in a.seeds:
        rows = {k: [] for k in C}
        for f in range(5):
            R = ROOT / f"runs/eg_solo/eg_cv_fold{f}"
            (br, bk), (nr, nk) = [(R / f"{m}_s{s}", json.loads((R / f"{m}_s{s}/run_meta.json").read_text())["best_checkpoint"].split("/")[-1])
                                  for m in ("mertech_baseline", "mertech_baseline_note_or")]
            v, n, names, _ = B.method_counts(br, bk, nr, nk, a.split)
            fr = np.stack([B.chunk_counts(b["ipt"], b["y"], b["onset"], b["y_on"]) for b in nd.load_cache(br, bk, a.split)])
            tr = json.loads((ROOT / f"data/splits/eg_solo/cv5_s42_fold{f}.json").read_text())[f"{a.split}_tracks"]
            nc = [int(np.ceil(sf.info(str(ROOT / f"datasets/EG_Solo/audio/{t}.wav")).duration / 5 - 1e-3)) for t in tr]
            assert sum(nc) == len(v) == len(n), (f, sum(nc), len(v), len(n)); tid = np.repeat(np.arange(len(tr)), nc)
            for k, x in (("frame", fr), ("vote", v), ("note", n)):
                rows[k] += [x[tid == t].sum(0) for t in range(len(tr))]
            if s == a.seeds[0]:
                ids += tr
        for k in C:
            C[k].append(np.stack(rows[k]))
    C = {k: np.stack(x) for k, x in C.items()}; T = len(ids); sub = [names.index(c) for c in SUB]
    w = np.stack([np.bincount(r, minlength=T) for r in np.random.default_rng(0).integers(0, T, size=(a.n, T))])
    obs = {k: f1s(x.sum(1), sub) for k, x in C.items()}; bs = {k: f1s(np.einsum("bt,stcm->bscm", w, x), sub) for k, x in C.items()}
    res = {"split": a.split, "n_tracks": T, "seeds": a.seeds, "methods": {}, "pairs": {}}
    for k, x in C.items():
        c = x.sum(1); cls = 2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1); t = c.sum(1)
        res["methods"][k] = {**{m: v.tolist() for m, v in obs[k].items()}, "P": (t[:, 0] / np.maximum(t[:, 2], 1)).tolist(),
                             "R": (t[:, 0] / np.maximum(t[:, 1], 1)).tolist(), "per_class_f1": dict(zip(names, cls.mean(0).tolist()))}
        print(k, {m: round(100 * float(np.mean(v)), 1) for m, v in res["methods"][k].items() if m != "per_class_f1"})
    for x, y in (("vote", "frame"), ("note", "frame"), ("note", "vote")):
        for m in ("MI", "MA", "SUB"):
            d = (bs[x][m] - bs[y][m]).mean(1); o = obs[x][m] - obs[y][m]; lo, hi = np.percentile(d, [2.5, 97.5])
            p = min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            res["pairs"][f"{x}-{y}:{m}"] = {"diff": float(o.mean()), "ci95": [float(lo), float(hi)], "p_two_sided": float(p)}
            print(f"{x}-{y} {m}: {100*o.mean():+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] p {p:.4f}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
