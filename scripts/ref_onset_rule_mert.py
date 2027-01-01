#!/usr/bin/env python
"""MERT + class rule of the MuQ-LC decoder at detected vs reference onsets (experiments/plan_0101_rule_ref_onset.md). No training, no tuning.

    python scripts/ref_onset_rule_mert.py [--workers 5]
Stage 1 recomputes the five known cells and stops on any mismatch; only then stage 2 computes rule decoder + reference onsets.
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
import mir_eval  # noqa: E402
import bootstrap_note_vs_vote as B  # noqa: E402
import note_decode_exp as nd  # noqa: E402
import metrics_ipt  # noqa: E402
from analyze_note_voting import onset_starts, vote  # noqa: E402
from cross_rule_mert import CK, FPS, MARGIN, greedy, rule_scores  # noqa: E402

AN = ROOT / "experiments/analysis"; OUT = AN / "ref_onset_rule_mert_last_test.json"
SEEDS = ["42", "2026", "2027", "2028", "2029"]
RUN = {"tech99": "runs/guzheng/paper_repro_lrfix", "huqin": "runs/huqin/huqin_lrfix", "goat": "runs/goat/goat"}
EXPECT = {"frame_pred": (91.8, 76.2, 76.3), "frame_ref": (86.4, 64.6, 77.9), "vote_pred": (92.3, 79.6, 81.1), "vote_ref": (93.2, 90.9, 88.9), "rule_pred": (90.3, 76.7, 79.7)}


def rule_counts(ch, prm, key):
    """Per class [tp, ref, est] with note starts from ch[key], and tp from mir_eval's optimal matching as a cross-check."""
    C = len(prm["eta"]); r = np.zeros((C, 3), int); opt = np.zeros(C, int); eta = np.array(prm["eta"])
    for b in ch:
        p = b["ipt"].astype(np.float32); st = onset_starts(b[key].astype(np.float32), B.ON_TH); ref = nd.rising(b["y_on"] > 0)
        ap, am = rule_scores(p, st, prm["dplus_ms"] / 1000, prm["dminus_ms"] / 1000); a0 = np.nan_to_num(ap, nan=-1)
        sel = ~np.isnan(ap) & (a0 - 0.5 * am >= MARGIN) & (a0 >= eta)
        for c in range(C):
            e, g = st[sel[:, c]], ref[b["y"][c][ref] > 0]; r[c] += greedy(e, g), len(g), len(e)
            if len(e) and len(g):
                opt[c] += len(mir_eval.util.match_events(g / FPS, e / FPS, B.TOL))
    return r.tolist(), opt.tolist()


def load(ds, s):
    run = f"{RUN[ds]}/mertech_baseline_s{s}"; ch = nd.load_cache(ROOT / run, CK, "test"); names = list(metrics_ipt.IPT_NAMES)
    prm = json.loads((AN / f"cross_readout_A_{ds}_test.json").read_text())["params"][s][0]["rule"]
    return run, ch, names, prm


def known(job):
    ds, s = job; run, ch, names, prm = load(ds, s); r = {}
    for o, key in (("pred", "onset"), ("ref", "y_on")):
        f = v = 0
        for b in ch:
            p, on = b["ipt"].astype(np.float32), b[key].astype(np.float32)
            f = f + B.chunk_counts(p, b["y"], on, b["y_on"]); v = v + B.chunk_counts(vote(p, onset_starts(on, B.ON_TH), "onset_only", B.FR_TH), b["y"], on, b["y_on"])
        r["frame_" + o], r["vote_" + o] = f.tolist(), v.tolist()
    r["rule_pred"], opt = rule_counts(ch, prm, "onset")
    old = json.loads((ROOT / f"runs/cross_readout/A_{ds}_s{s}.json").read_text()); assert old["params"]["rule"] == prm and old["classes"] == names and old["run"] == run
    d = int(np.abs(np.array(old["counts"]["rule_tuned"]).sum(0) - r["rule_pred"]).sum())
    return ds, s, {"run": run, "params": prm, "counts": r, "tp_optimal_matching": {"rule_pred": opt}, "rule_pred_diff_to_stored": d,
                   "n_onsets": {k: int(sum(len(onset_starts(b[q].astype(np.float32), B.ON_TH)) for b in ch)) for k, q in (("pred", "onset"), ("ref", "y_on"))}}, names


def new(job):
    ds, s = job; _, ch, _, prm = load(ds, s); return (ds, s, *rule_counts(ch, prm, "y_on"))


def score(c, names, ds):
    c = np.array(c); t = c.sum(0); f = 2 * c[:, 0] / np.maximum(c[:, 1] + c[:, 2], 1)
    sub = [i for i, n in enumerate(names) if (n in nd.HUQIN_MA7 if ds == "huqin" else ds == "goat" or n != "tremolo")]
    return {"MI": 2 * t[0] / (t[1] + t[2]), "MA": f.mean(), "MA*": f[sub].mean(), "P": t[0] / t[2], "R": t[0] / t[1]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=5); a = ap.parse_args(); assert not OUT.exists(), OUT
    jobs = [(d, s) for d in RUN for s in SEEDS]; D = {d: {} for d in RUN}; N = {}
    with Pool(a.workers) as pool:
        for ds, s, x, names in pool.imap_unordered(known, jobs, chunksize=1):
            D[ds][s] = x; N[ds] = names
        bad = []
        for k, e in EXPECT.items():
            for ds, want in zip(RUN, e):
                m = 100 * np.mean([score(D[ds][s]["counts"][k], N[ds], ds)["MI"] for s in SEEDS]); print(f"check {k:10s} {ds:6s} {m:.3f} expected {want}", flush=True)
                if round(m, 1) != want:
                    bad.append((k, ds, m, want))
        df = {(d, s): D[d][s]["rule_pred_diff_to_stored"] for d, s in jobs}; print("rule_pred vs stored counts, summed |diff|:", df)
        if bad or any(df.values()):
            sys.exit(f"MISMATCH, stopped before the new cell: {bad} {df}")
        for ds, s, c, opt in pool.imap_unordered(new, jobs, chunksize=1):
            D[ds][s]["counts"]["rule_ref"] = c; D[ds][s]["tp_optimal_matching"]["rule_ref"] = opt
    res = {"plan": "experiments/plan_0101_rule_ref_onset.md", "post_hoc": True, "ckpt": CK, "split": "test", "seeds": SEEDS, "count_format": "per class [tp, ref, est]", "datasets": {}}
    for ds in RUN:
        per = {k: {s: score(D[ds][s]["counts"][k], N[ds], ds) for s in SEEDS} for k in list(EXPECT) + ["rule_ref"]}
        mean = {k: {m: float(np.mean([x[m] for x in v.values()])) for m in ("MI", "MA", "MA*", "P", "R")} for k, v in per.items()}
        diff = {s: {m: per["rule_ref"][s][m] - per["rule_pred"][s][m] for m in mean["rule_ref"]} for s in SEEDS}
        res["datasets"][ds] = {"classes": N[ds], "runs": {s: D[ds][s] for s in SEEDS}, "per_seed": per, "mean": mean, "rule_ref_minus_pred": diff}
        print("==", ds)
        for s in SEEDS + ["mean"]:
            g = lambda k: mean[k] if s == "mean" else per[k][s]
            print(s, *(" ".join(f"{m} {100 * g(k)[m]:.2f}" for m in g(k)) + " |" for k in ("rule_pred", "rule_ref")), "dMI %+.2f" % (100 * (g("rule_ref")["MI"] - g("rule_pred")["MI"])))
        print("MI up in", sum(x["MI"] > 0 for x in diff.values()), "of 5; optimal matching - greedy tp:", {k: [int(sum(D[ds][s]["tp_optimal_matching"][k]) - np.array(D[ds][s]["counts"][k])[:, 0].sum()) for s in SEEDS] for k in ("rule_pred", "rule_ref")})
    OUT.write_text(json.dumps(res, indent=1, default=float)); print("->", OUT)


if __name__ == "__main__":
    main()
