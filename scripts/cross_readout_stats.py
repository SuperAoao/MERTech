#!/usr/bin/env python
"""Pool the count files of cross_rule_mert.py / muqlc/cross_frame.py and compare the readouts (experiments/plan_1228_cross_readout.md).

    python scripts/cross_readout_stats.py --dataset huqin --group seeds x_s42.json x_s2026.json ... --out y.json     fixed split, one file per seed
    ... --cv     files are fold<k>_s<seed>.json; the test folds of a seed are pooled
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
from bootstrap_readout import f1s  # noqa: E402
SUB = {"tech99": ["vibrato", "plucks", "UP", "DP", "glissando", "PN"], "huqin": ["Normal", "Vibrato", "UPort", "DPort", "Trill", "DTG", "Tremolo"],
       "goat": ["normal", "dead", "palm_mute", "slide", "bend", "pull", "hammer", "vibrato"]}
PAIRS = [("vote_fixed", "frame_fixed"), ("vote_tuned", "frame_tuned"), ("vote_tuned", "rule_tuned"), ("rule_tuned", "frame_tuned")]


def by_track(j, ds):  # model A stores chunks: map them to recordings
    ids = j.get("tracks"); X = {k: np.array(v) for k, v in j["counts"].items()}
    if ids is None:
        import note_decode_exp as nd
        import note_residual_mert as N
        ch = nd.load_cache(j["run"], "last_model", j["split"]) if ds == "tech99" else X["vote_fixed"]; cv = re.search(r"huqin_cv_fold(\d)", j["run"])
        if cv:
            from bootstrap_readout_cv_mert import n_chunks
            ids = json.loads((ROOT / f"data/splits/huqin/cv5_s42_fold{cv.group(1)}.json").read_text())["test_tracks"]; t = np.repeat(np.arange(len(ids)), [n_chunks("huqin", i) for i in ids]); assert len(t) == len(ch)
        else:
            t, ids, _ = N.tracks("huqin_fixed" if ds == "huqin" else ds, j["run"], "", ch, j["classes"])
        X = {k: np.stack([x[t == i].sum(0) for i in range(len(ids))]) for k, x in X.items()}
    return ids, X


ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--dataset", required=True); ap.add_argument("--cv", action="store_true"); ap.add_argument("--n", type=int, default=10000); ap.add_argument("--out", required=True)
a = ap.parse_args(); S = {}
for f in a.files:
    j = json.loads(Path(f).read_text()); assert j["split"] == "test"; s = re.search(r"_s(\d+)\.json$", f).group(1); S.setdefault(s, []).append((j, *by_track(j, a.dataset)))
ids = [t for x in next(iter(S.values())) for t in x[1]]; names = j["classes"]; sub = [names.index(c) for c in SUB[a.dataset]]; assert len(set(ids)) == len(ids)
assert all([t for x in v for t in x[1]] == ids for v in S.values()), "every seed must cover the same recordings in the same order"
X = {m: np.stack([np.concatenate([x[2][m] for x in v]) for v in S.values()]) for m in j["counts"]}  # [seed, recording, class, 3]
if a.dataset == "huqin":
    unit = [t.split("/")[1].rsplit("-part", 1)[0] for t in ids]
else:
    unit = [json.loads((ROOT / "data/splits/goat/split_s42.json").read_text())["song_group"][t] for t in ids] if a.dataset == "goat" else ids
g = np.unique(unit, return_inverse=True)[1]; n = int(g.max()) + 1; w = np.stack([np.bincount(r, minlength=n) for r in np.random.default_rng(0).integers(0, n, size=(a.n, n))])[:, g]
ob = {m: f1s(x.sum(1), sub) for m, x in X.items()}; bs = {m: f1s(np.einsum("bt,stcm->bscm", w, x), sub) for m, x in X.items()}
res = {"dataset": a.dataset, "model": j["model"], "seeds": list(S), "n_recordings": len(ids), "n_units": n, "methods": {}, "pairs": {}, "params": {s: [x[0]["params"] for x in v] for s, v in S.items()}}
print(f"== {j['model']} {a.dataset} {'5-fold' if a.cv else 'fixed'} seeds {len(S)} recordings {len(ids)} units {n}")
for m, x in sorted(X.items()):
    c = x.sum(1); t = c.sum(1); res["methods"][m] = {**{k: v.tolist() for k, v in ob[m].items()}, "P": (t[:, 0] / t[:, 2]).tolist(), "R": (t[:, 0] / t[:, 1]).tolist(),
                                                       "per_class_f1": dict(zip(names, (2 * c[..., 0] / np.maximum(c[..., 1:].sum(-1), 1)).mean(0).tolist()))}
    q = res["methods"][m]; print(f"{m:12s}", " / ".join("%.1f±%.1f" % (100 * np.mean(q[k]), 100 * np.std(q[k], ddof=1)) for k in ("MI", "MA", "SUB")), "P/R %.1f/%.1f" % (100 * np.mean(q["P"]), 100 * np.mean(q["R"])), {k: round(100 * v, 1) for k, v in q["per_class_f1"].items()})
for x, y in PAIRS:
    for k in ("MI", "MA", "SUB"):
        d = (bs[x][k] - bs[y][k]).mean(1); o = float((ob[x][k] - ob[y][k]).mean()); lo, hi = np.percentile(d, [2.5, 97.5]); p = float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        res["pairs"][f"{x}-{y}:{k}"] = {"diff": o, "ci95": [float(lo), float(hi)], "p_two_sided": p}; print(f"  {x} - {y} {k}: {100*o:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] p {p:.4f}")
Path(a.out).write_text(json.dumps(res, indent=1))
