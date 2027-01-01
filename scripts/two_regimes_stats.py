#!/usr/bin/env python
"""Pool scripts/two_regimes_mert.py / muqlc/two_regimes.py over the seeds (experiments/plan_0102_two_regimes.md).

    python scripts/two_regimes_stats.py --model A --dataset goat --dir runs/two_regimes --out y.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
from bootstrap_readout import f1s  # noqa: E402
SUB = {"tech99": ["vibrato", "plucks", "UP", "DP", "glissando", "PN"], "huqin": ["Normal", "Vibrato", "UPort", "DPort", "Trill", "DTG", "Tremolo"],
       "goat": ["normal", "dead", "palm_mute", "slide", "bend", "pull", "hammer", "vibrato"]}
SEEDS = {"A": ["42", "2026", "2027", "2028", "2029"], "B": ["42", "123", "3407", "2026", "2027"]}
REF = {("B", "tech99"): "fixed_note_residual_muqlc_tech99_test", ("B", "huqin"): "fixed_note_residual_muqlc_huqin_test", ("B", "goat"): "note_residual_muqlc_goat_test"}
PAIRS = [(x, y, g) for g in ("fixed", "tuned") for x, y in (("vote", "frame"), ("vote", "rule"), ("note_head", "vote"), ("correction", "vote")) if (y, g) != ("rule", "fixed")]
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--n", type=int, default=10000); ap.add_argument("--out", required=True); a = ap.parse_args()
J = [json.loads(Path(f"{a.dir}/{a.model}_{a.dataset}_s{s}.json").read_text()) for s in SEEDS[a.model]]; ids, names = J[0]["tracks"], J[0]["classes"]; assert all(j["tracks"] == ids and j["classes"] == names for j in J)
sub = [names.index(c) for c in SUB[a.dataset]]; X = {m: np.stack([np.array(j["counts"][m]) for j in J]) for m in J[0]["counts"]}
if "groups" in J[0]:
    unit = J[0]["groups"]
elif a.dataset == "huqin":
    unit = [t.split("/")[1].rsplit("-part", 1)[0] for t in ids]
else:
    unit = [json.loads((ROOT / "data/splits/goat/split_s42.json").read_text())["song_group"][t] for t in ids] if a.dataset == "goat" else ids
g = np.unique(unit, return_inverse=True)[1]; n = int(g.max()) + 1; w = np.stack([np.bincount(r, minlength=n) for r in np.random.default_rng(0).integers(0, n, size=(a.n, n))])[:, g]
ob = {m: f1s(x.sum(1), sub) for m, x in X.items()}; bs = {m: f1s(np.einsum("bt,stcm->bscm", w, x), sub) for m, x in X.items()}
if (a.model, a.dataset) in REF:  # the published tuned cells of MuQ-LC
    r = json.loads((ROOT / f"experiments/analysis/{REF[a.model, a.dataset]}.json").read_text()); assert [str(s) for s in r["seeds"]] == SEEDS["B"]
    for m, k in (("rule", "decoder"), ("vote", "vote"), ("note_head", "note_head"), ("correction", "all_res")):
        for q, z in (("MI", "MI"), ("MA", "MA"), ("SUB", r["sub_name"])):
            assert np.abs(ob[m + "_tuned"][q] - np.array(r["per_seed"][k][z])).max() < 1e-9, (m, q)
res = {"plan": "experiments/plan_0102_two_regimes.md", "post_hoc": True, "model": a.model, "dataset": a.dataset, "seeds": SEEDS[a.model], "n_recordings": len(ids), "n_units": n, "classes": names, "methods": {}, "pairs": {},
       "params": {s: j["params"] for s, j in zip(SEEDS[a.model], J)}, "counts_per_seed": {m: x.sum(1).tolist() for m, x in X.items()}}
for m, x in X.items():
    c = x.sum(1); t = c.sum(1); res["methods"][m] = {**{k: v.tolist() for k, v in ob[m].items()}, "P": (t[:, 0] / t[:, 2]).tolist(), "R": (t[:, 0] / t[:, 1]).tolist(),
                                                    "per_class_f1": dict(zip(names, (2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)).mean(0).tolist()))}
    print(a.model, a.dataset, f"{m:17s}", " / ".join("%.1f" % (100 * np.mean(res["methods"][m][k])) for k in ("MI", "MA", "SUB")), "P/R %.1f/%.1f" % tuple(100 * np.mean(res["methods"][m][k]) for k in ("P", "R")))
for x, y, r in PAIRS:
    for k in ("MI", "MA", "SUB"):
        d = (bs[f"{x}_{r}"][k] - bs[f"{y}_{r}"][k]).mean(1); o = float((ob[f"{x}_{r}"][k] - ob[f"{y}_{r}"][k]).mean()); lo, hi = np.percentile(d, [2.5, 97.5]); p = float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        res["pairs"][f"{x}-{y}|{r}:{k}"] = {"diff": o, "ci95": [float(lo), float(hi)], "p_two_sided": None if a.dataset == "huqin" else p}
        if k != "MA":
            print("   ", r, f"{x}-{y} {k}: {100*o:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]", "" if a.dataset == "huqin" else f"p {p:.4f}")
assert not Path(a.out).exists(), a.out; Path(a.out).write_text(json.dumps(res, indent=1))
