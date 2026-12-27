#!/usr/bin/env python
"""Readout contrast (vote - frame, same MERT baseline model) pooled over the 5 CV folds, seed 42.

ckpt last (primary): last epoch, note_cache/last_model; ckpt selected: best validation frame F1.
unit recording, and piece for HuQin (all parts / instrument versions of a piece form one cluster).
    python scripts/bootstrap_readout_cv_mert.py --dataset huqin --ckpt last --out experiments/analysis/readout_cv_mert_huqin_last_test.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
import note_decode_exp as nd  # noqa: E402
from bootstrap_readout import f1s  # noqa: E402
from bootstrap_readout_ckpt import counts  # noqa: E402
SUB = {"eg": ["normal", "slide", "bend", "trill", "mute", "pull", "hammer"], "huqin": nd.HUQIN_MA7,
       "tech99": ["vibrato", "plucks", "UP", "DP", "glissando", "PN"], "goat": ["normal", "dead", "palm_mute", "slide", "bend", "pull", "hammer", "vibrato"]}
DIR = {"eg": ("runs/eg_solo/eg_cv_fold", "data/splits/eg_solo"), "huqin": ("runs/huqin/huqin_cv_fold", "data/splits/huqin"),
       "tech99": ("runs/guzheng/tech99_cv_fold", "data/splits/tech99"), "goat": ("runs/goat/goat_cv_fold", "data/splits/goat")}


def n_chunks(ds, tid):
    if ds == "tech99":
        import torch
        return int(np.ceil(torch.load(next((ROOT / "datasets/Guzheng_Tech99/data").glob(f"*/{tid}_multi9898.pt")))["IPT_label"].shape[1] / 375))
    if ds in ("eg", "goat"):
        import soundfile as sf
        return int(np.ceil(sf.info(str(ROOT / ("datasets/EG_Solo" if ds == "eg" else "datasets/GOAT/eg") / f"audio/{tid}.wav")).duration / 5 - 1e-3))
    from load_data_huqin import load_huqin_tracks
    return len(load_huqin_tracks([tid], pad_chunks=False)[1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=list(DIR), required=True)
    ap.add_argument("--ckpt", choices=["selected", "last"], required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    X = {"frame": [], "vote": []}; ids = []; per_fold = {}
    for k in a.folds:
        R = ROOT / f"{DIR[a.dataset][0]}{k}/mertech_baseline_s42"
        ck = "last_model" if a.ckpt == "last" else json.loads((R / "run_meta.json").read_text())["best_checkpoint"].split("/")[-1]
        f, v, names, _ = counts(str(R), ck, a.split); sub = [names.index(c) for c in SUB[a.dataset]]
        tr = json.loads((ROOT / DIR[a.dataset][1] / f"cv5_s42_fold{k}.json").read_text())[f"{a.split}_tracks"]
        tr = sorted(tr, key=lambda t: t + ".flac") if a.dataset == "tech99" else tr  # loader order
        nc = [n_chunks(a.dataset, t) for t in tr]; assert sum(nc) == len(f), (k, sum(nc), len(f))
        tid = np.repeat(np.arange(len(tr)), nc); ids += tr
        for m, x in (("frame", f), ("vote", v)):
            X[m] += [x[tid == i].sum(0) for i in range(len(tr))]
        fo, vo = f1s(f.sum(0)[None], sub), f1s(v.sum(0)[None], sub)
        per_fold[k] = {m: [float(fo[m][0]), float(vo[m][0])] for m in fo}
        print("fold", k, ck, "frame/vote", {m: [round(100 * z, 1) for z in q] for m, q in per_fold[k].items()})
    assert len(set(ids)) == len(ids) or a.split != "test"
    X = {m: np.stack(x) for m, x in X.items()}; units = {"recording": np.arange(len(ids))}
    if a.dataset == "huqin":
        units["piece"] = np.unique([t.split("/")[1].rsplit("-part", 1)[0] for t in ids], return_inverse=True)[1]
    if a.dataset == "goat":
        sg = json.loads((ROOT / "data/splits/goat/split_s42.json").read_text())["song_group"]; units["song"] = np.unique([sg[t] for t in ids], return_inverse=True)[1]
    res = {"dataset": a.dataset, "ckpt": a.ckpt, "split": a.split, "folds": a.folds, "n_tracks": len(ids), "per_fold_frame_vote": per_fold, "methods": {}, "vote-frame": {}}
    for m, x in X.items():
        c = x.sum(0); t = c.sum(0)
        res["methods"][m] = {**{q: float(z[0]) for q, z in f1s(c[None], sub).items()}, "P": float(t[0] / t[2]), "R": float(t[0] / t[1]),
                             "per_class_f1": dict(zip(names, (2 * c[:, 0] / np.maximum(c[:, 1] + c[:, 2], 1)).tolist())), "n_ref": dict(zip(names, c[:, 1].tolist()))}
        print(m, {q: round(100 * z, 1) if isinstance(z, float) else {c_: round(100 * y, 1) for c_, y in z.items()} for q, z in res["methods"][m].items() if q != "n_ref"})
    scopes = [(u, g, X) for u, g in units.items()]
    if a.dataset == "huqin" and a.split == "test":  # secondary: without the pieces of the official test split, whose results were seen
        pc = lambda t: t.split("/")[1].rsplit("-part", 1)[0]
        seen = {pc(t) for t in json.loads((ROOT / "data/splits/huqin/huqin_piece_split_s42.json").read_text())["test_tracks"]}
        keep = np.array([pc(t) not in seen for t in ids])
        if keep.any():
            scopes.append(("piece_unseen", np.unique(units["piece"][keep], return_inverse=True)[1], {m: x[keep] for m, x in X.items()}))
    for u, g, Y in scopes:
        n = int(g.max()) + 1; pt = {m: f1s(x.sum(0)[None], sub) for m, x in Y.items()}; w = np.stack([np.bincount(r, minlength=n) for r in np.random.default_rng(0).integers(0, n, size=(a.n, n))])[:, g]
        b = {m: f1s(np.einsum("bt,tcm->bcm", w, x), sub) for m, x in Y.items()}
        for q in ("MI", "MA", "SUB"):
            d = b["vote"][q] - b["frame"][q]; o = float(pt["vote"][q][0] - pt["frame"][q][0])
            lo, hi = np.percentile(d, [2.5, 97.5]); p = min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            res["vote-frame"][f"{u}:{q}"] = {"n_units": n, "diff": o, "ci95": [float(lo), float(hi)], "p_two_sided": float(p)}
            print(f"  {u}({n}) {q}: {100*o:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] p {p:.4f}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
