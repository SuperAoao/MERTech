#!/usr/bin/env python
"""Note-level fusion rules on the same MERT baseline outputs (experiments/plan_1226_vote_rules.md; no training).

frame       frame-wise readout
all_argmax  mean over all frames of the note, one class (fusion rule of Li et al., ISMIR 2022)
all_th      mean over all frames, classes >= 0.5
act_argmax  mean over the active frames (max class prob >= 0.5), one class; no output without active frames
act_th      mean over the active frames, classes >= 0.5 (our vote)
Every rule writes to the first ONSET_SPAN frames of the note; events depend only on the classes at the onset frame.
    CUDA_VISIBLE_DEVICES="" python scripts/bootstrap_vote_rules.py --dataset tech99 --out experiments/analysis/vote_rules_mert_tech99_last_test.json
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
import bootstrap_note_vs_vote as B  # noqa: E402
import note_decode_exp as nd  # noqa: E402
from analyze_note_voting import ONSET_SPAN, onset_starts  # noqa: E402
from bootstrap_readout import f1s  # noqa: E402
import metrics_ipt  # noqa: E402
RULES = ("frame", "all_argmax", "all_th", "act_argmax", "act_th")
PAIRS = [("act_th", "all_argmax")] + [(r, "frame") for r in RULES[1:]] + [
    ("act_argmax", "all_argmax"), ("act_th", "all_th"), ("all_th", "all_argmax"), ("act_th", "act_argmax")]
SUB = {"tech99": None, "huqin": nd.HUQIN_MA7, "huqin_cv": nd.HUQIN_MA7, "eg_cv": ["normal", "slide", "bend", "trill", "mute", "pull", "hammer"],
       "goat": ["normal", "dead", "palm_mute", "slide", "bend", "pull", "hammer", "vibrato"]}
S5 = (42, 2026, 2027, 2028, 2029)
RUNS = {"tech99": [f"runs/guzheng/paper_repro_lrfix/mertech_baseline_s{s}" for s in S5],
        "huqin": [f"runs/huqin/huqin_lrfix/mertech_baseline_s{s}" for s in S5],
        "eg_cv": [f"runs/eg_solo/eg_cv_fold{k}/mertech_baseline_s42" for k in range(5)],
        "huqin_cv": [f"runs/huqin/huqin_cv_fold{k}/mertech_baseline_s42" for k in range(5)],
        "goat": [f"runs/goat/goat/mertech_baseline_s{s}" for s in (42, 2026, 2027)]}


def apply_rule(p, starts, rule):
    if rule == "frame":
        return p
    out = p.copy(); bounds = list(starts) + [p.shape[1]]
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = p[:, a:b]
        if rule.startswith("act"):
            act = seg.max(0) >= B.FR_TH
            if not act.any():
                continue  # nothing reaches the threshold: no event, as in vote()
            seg = seg[:, act]
        m = seg.mean(1)
        if rule.endswith("argmax"):
            m = np.eye(len(m), dtype=np.float32)[m.argmax()]
        out[:, a:min(b, a + ONSET_SPAN)] = m[:, None]
    return out


def run_counts(job):
    run, split = job; ch = nd.load_cache(str(ROOT / run), "last_model", split); out = []
    for b in ch:
        p, st = b["ipt"].astype(np.float32), onset_starts(b["onset"].astype(np.float32), B.ON_TH)
        out.append([B.chunk_counts(apply_rule(p, st, r), b["y"], b["onset"], b["y_on"]) for r in RULES])
    return np.array(out), list(metrics_ipt.IPT_NAMES)  # [chunk, rule, class, 3]


def piece(t):
    return t.split("/")[1].rsplit("-part", 1)[0]


def track_info(ds, split, k, n, names):
    """Chunk -> recording index, recording ids, resampling unit of every recording."""
    if ds in ("tech99", "huqin"):
        ch = nd.load_cache(str(ROOT / RUNS[ds][0]), "last_model", split); tid = B.track_ids_of_chunks(split, n, names, ch)
        if ds == "tech99":
            ids = [str(i) for i in range(tid.max() + 1)]; return tid, ids, ids
        from config_huqin import SPLIT_FILE
        ids = json.loads((ROOT / SPLIT_FILE).read_text())[f"{split}_tracks"]; return tid, ids, [piece(t) for t in ids]
    if ds == "goat":
        import soundfile as sf
        sp = json.loads((ROOT / "data/splits/goat/split_s42.json").read_text()); ids = sp[f"{split}_tracks"]
        nc = [int(np.ceil(sf.info(str(ROOT / sp["dataset_root"] / f"audio/{t}.wav")).duration / 5 - 1e-3)) for t in ids]
        unit = [sp["song_group"][t] for t in ids]
    else:
        from bootstrap_readout_cv_mert import DIR, n_chunks
        d = "eg" if ds == "eg_cv" else "huqin"
        ids = json.loads((ROOT / DIR[d][1] / f"cv5_s42_fold{k}.json").read_text())[f"{split}_tracks"]
        nc = [n_chunks(d, t) for t in ids]; unit = [piece(t) for t in ids] if d == "huqin" else ids
    assert sum(nc) == n, (ds, k, sum(nc), n)
    return np.repeat(np.arange(len(ids)), nc), ids, unit


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=list(RUNS), required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=10000); ap.add_argument("--jobs", type=int, default=5); ap.add_argument("--out", required=True); a = ap.parse_args()
    ds = a.dataset; cv = ds.endswith("_cv")
    with Pool(a.jobs) as pool:
        R = pool.map(run_counts, [(r, a.split) for r in RUNS[ds]])
    names = R[0][1]; metrics_ipt.IPT_NAMES = list(names); X, ids, unit = [], [], []
    for k, (c, _) in enumerate(R):
        if cv or k == 0:
            tid, i, u = track_info(ds, a.split, k, len(c), names); ids += i; unit += u
        assert len(tid) == len(c)
        X.append(np.stack([c[tid == t].sum(0) for t in range(tid.max() + 1)]))
    X = np.concatenate(X)[None] if cv else np.stack(X)  # [seed, recording, rule, class, 3]
    assert len(set(ids)) == len(ids) == X.shape[1]
    sub = [names.index(c) for c in (SUB[ds] or [x for x in names if x != "tremolo"])]; K = ("MI", "MA", "SUB")
    res = {"dataset": ds, "ckpt": "last", "split": a.split, "runs": RUNS[ds], "n_tracks": len(ids), "rules": {}, "pairs": {}}
    for j, r in enumerate(RULES):
        c = X[:, :, j].sum(1); q = f1s(c, sub); t = c.sum(1)
        res["rules"][r] = {**{k: q[k].tolist() for k in K}, "P": (t[:, 0] / t[:, 2]).tolist(), "R": (t[:, 0] / t[:, 1]).tolist(),
                           "per_class_f1": dict(zip(names, (2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)).mean(0).tolist()))}
        print(f"{ds:8s} {r:10s}", *(f"{k} {100*np.mean(res['rules'][r][k]):.1f}" for k in (*K, "P", "R")), {n: round(100 * v, 1) for n, v in res["rules"][r]["per_class_f1"].items()})
    un = np.unique(unit, return_inverse=True)[1]; units = {"recording": np.arange(len(ids))}
    if un.max() + 1 < len(ids):
        units = {"piece": un, **units}  # the primary unit comes first
    for u, g in units.items():
        n = int(g.max()) + 1; w = np.stack([np.bincount(r, minlength=n) for r in np.random.default_rng(0).integers(0, n, size=(a.n, n))])[:, g].astype(np.float64)
        b = {r: f1s(np.einsum("bt,stcm->bscm", w, X[:, :, j].astype(np.float64)), sub) for j, r in enumerate(RULES)}
        for x, y in PAIRS:
            for k in K:
                o = np.array(res["rules"][x][k]) - np.array(res["rules"][y][k]); d = (b[x][k] - b[y][k]).mean(1)
                lo, hi = np.percentile(d, [2.5, 97.5]); p = min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
                res["pairs"][f"{u}:{x}-{y}:{k}"] = {"n_units": n, "diff": float(o.mean()), "ci95": [float(lo), float(hi)], "p_two_sided": float(p), "per_seed": o.tolist()}
                if u == list(units)[0] and k != "MA":
                    print(f"  {u}({n}) {x}-{y} {k}: {100*o.mean():+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] p {p:.4f} seeds>0 {(o > 0).sum()}/{len(o)}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
