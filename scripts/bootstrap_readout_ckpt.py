"""Readout contrast (vote - frame, same baseline model) by checkpoint and resampling unit, MERT.

checkpoint: selected (validation frame F1) or last epoch (note_cache/last_model, weights from last.pt; no selection at all)
unit: recording, or piece (HuQin: all parts / instrument versions of a piece form one cluster)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
import bootstrap_note_vs_vote as B  # noqa: E402
import note_decode_exp as nd  # noqa: E402
from bootstrap_readout import f1s  # noqa: E402
from analyze_note_voting import onset_starts, vote  # noqa: E402
import metrics_ipt  # noqa: E402


def counts(run, ck, split):
    ch = nd.load_cache(run, ck, split); names = list(metrics_ipt.IPT_NAMES); fr, vo = [], []
    for b in ch:
        fr.append(B.chunk_counts(b["ipt"], b["y"], b["onset"], b["y_on"]))
        pv = vote(b["ipt"].astype(np.float32), onset_starts(b["onset"].astype(np.float32), B.ON_TH), "onset_only", B.FR_TH)
        vo.append(B.chunk_counts(pv, b["y"], b["onset"], b["y_on"]))
    return np.stack(fr), np.stack(vo), names, ch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True, help="run_dir:selected_ckpt")
    ap.add_argument("--ckpt", choices=["selected", "last"], required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=10000); ap.add_argument("--out", required=True); a = ap.parse_args()
    F, V = [], []
    for spec in a.runs:
        r, ck = spec.split(":"); f, v, names, ch = counts(r, ck if a.ckpt == "selected" else "last_model", a.split)
        if not F:
            tid = B.track_ids_of_chunks(a.split, len(f), names, ch); hq = "Normal" in names
            sub = [names.index(c) for c in (nd.HUQIN_MA7 if hq else [x for x in names if x != "tremolo"])]
        F.append(np.stack([f[tid == t].sum(0) for t in range(tid.max() + 1)])); V.append(np.stack([v[tid == t].sum(0) for t in range(tid.max() + 1)]))
    F, V = np.stack(F), np.stack(V); units = {"recording": np.arange(F.shape[1])}
    if hq:
        from config_huqin import SPLIT_FILE
        pc = [t.split("/")[1].rsplit("-part", 1)[0] for t in json.loads((ROOT / SPLIT_FILE).read_text())[f"{a.split}_tracks"]]
        units["piece"] = np.unique(pc, return_inverse=True)[1]
    res = {"ckpt": a.ckpt, "split": a.split, "runs": a.runs, "methods": {}, "vote-frame": {}}
    for k, x in (("frame", F), ("vote", V)):
        c = x.sum(1); t = c.sum(1); o = f1s(c, sub)
        res["methods"][k] = {**{m: z.tolist() for m, z in o.items()}, "P": (t[:, 0] / t[:, 2]).tolist(), "R": (t[:, 0] / t[:, 1]).tolist(),
                             "per_class_f1": dict(zip(names, (2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)).mean(0).tolist()))}
        print(a.ckpt, a.split, k, {m: [round(100 * q, 1) for q in z] for m, z in res["methods"][k].items() if m != "per_class_f1"})
        print("    ", {c_: round(100 * z, 1) for c_, z in res["methods"][k]["per_class_f1"].items()})
    for u, g in units.items():
        n = g.max() + 1; d_u = [np.mean([f1s(V[i, g == j].sum(0), sub)["MI"] - f1s(F[i, g == j].sum(0), sub)["MI"] for i in range(len(F))]) for j in range(n)]
        res.setdefault("units_positive_MI", {})[u] = [int((np.array(d_u) > 0).sum()), int(n)]; print(f"  {u}: seed-mean MI difference > 0 in {(np.array(d_u) > 0).sum()}/{n}")
        w = np.stack([np.bincount(r, minlength=n) for r in np.random.default_rng(0).integers(0, n, size=(a.n, n))])[:, g]
        bf, bv = (f1s(np.einsum("bt,stcm->bscm", w, x), sub) for x in (F, V)); of, ov = f1s(F.sum(1), sub), f1s(V.sum(1), sub)
        for m in ("MI", "MA", "SUB"):
            d = (bv[m] - bf[m]).mean(1); o = ov[m] - of[m]; lo, hi = np.percentile(d, [2.5, 97.5]); p = min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            res["vote-frame"][f"{u}:{m}"] = {"n_units": int(n), "diff": float(o.mean()), "ci95": [float(lo), float(hi)], "p_two_sided": float(p), "seeds_positive": int((o > 0).sum())}
            print(f"  {u}({n}) {m}: {100*o.mean():+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] p {p:.4f} seeds>0 {(o>0).sum()}/{len(o)}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
