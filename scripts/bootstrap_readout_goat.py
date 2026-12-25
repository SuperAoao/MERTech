#!/usr/bin/env python
"""GOAT, MERT baseline: vote - frame of the same model, fixed split, mean over seeds, paired bootstrap over song groups.

ckpt last (primary): note_cache/last_model; ckpt selected: best validation frame F1 (experiments/plan_1226_goat.md).
    python scripts/bootstrap_readout_goat.py --ckpt last --seeds 42 --split test --out experiments/analysis/readout_goat_mert_last_test.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
from bootstrap_readout import f1s  # noqa: E402
from bootstrap_readout_ckpt import counts  # noqa: E402
SUB = ["normal", "dead", "palm_mute", "slide", "bend", "pull", "hammer", "vibrato"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", choices=["selected", "last"], required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--n", type=int, default=10000); ap.add_argument("--root", default="runs/goat/goat")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    sp = json.loads((ROOT / "data/splits/goat/split_s42.json").read_text()); tr = sp[f"{a.split}_tracks"]
    nc = [int(np.ceil(sf.info(str(ROOT / sp["dataset_root"] / f"audio/{t}.wav")).duration / 5 - 1e-3)) for t in tr]; tid = np.repeat(np.arange(len(tr)), nc)
    X = {"frame": [], "vote": []}
    for s in a.seeds:
        R = ROOT / a.root / f"mertech_baseline_s{s}"
        ck = "last_model" if a.ckpt == "last" else json.loads((R / "run_meta.json").read_text())["best_checkpoint"].split("/")[-1]
        f, v, names, _ = counts(str(R), ck, a.split); assert len(f) == sum(nc), (len(f), sum(nc))
        for m, x in (("frame", f), ("vote", v)):
            X[m].append(np.stack([x[tid == i].sum(0) for i in range(len(tr))]))
    X = {m: np.stack(x) for m, x in X.items()}  # [seed, recording, class, (tp, ref, pred)]
    sub = [names.index(c) for c in SUB]; K = ("MI", "MA", "SUB")
    res = {"ckpt": a.ckpt, "split": a.split, "seeds": a.seeds, "n_tracks": len(tr), "methods": {}, "vote-frame": {}}
    for m, x in X.items():
        c = x.sum(1); q = f1s(c, sub); t = c.sum(1)
        res["methods"][m] = {**{k: q[k].tolist() for k in K}, "P": (t[:, 0] / t[:, 2]).tolist(), "R": (t[:, 0] / t[:, 1]).tolist(),
                             "per_class_f1": dict(zip(names, (2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)).mean(0).tolist())), "n_ref": dict(zip(names, c[0, :, 1].tolist()))}
        print(m, {k: (np.round(100 * np.mean(v), 1) if isinstance(v, list) else {c_: round(100 * y, 1) for c_, y in v.items()}) for k, v in res["methods"][m].items() if k != "n_ref"})
    song = np.unique([sp["song_group"][t] for t in tr], return_inverse=True)[1]
    for u, g in (("song", song), ("recording", np.arange(len(tr)))):
        n = int(g.max()) + 1; w = np.stack([np.bincount(r, minlength=n) for r in np.random.default_rng(0).integers(0, n, size=(a.n, n))])[:, g]
        b = {m: [f1s(np.einsum("bt,tcm->bcm", w, y), sub) for y in x] for m, x in X.items()}
        for k in K:
            d = np.mean([v[k] - f[k] for v, f in zip(b["vote"], b["frame"])], 0); o = float(np.mean(np.array(res["methods"]["vote"][k]) - np.array(res["methods"]["frame"][k])))
            lo, hi = np.percentile(d, [2.5, 97.5]); p = min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            res["vote-frame"][f"{u}:{k}"] = {"n_units": n, "diff": o, "ci95": [float(lo), float(hi)], "p_two_sided": float(p)}
            print(f"  {u}({n}) {k}: {100*o:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] p {p:.4f}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
