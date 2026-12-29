#!/usr/bin/env python
"""MERT baseline read out with the class rule of the MuQ-LC decoder (experiments/plan_1228_cross_readout.md). No training.

    python scripts/cross_rule_mert.py --run <run dir> --out x.json [--split test]      per-chunk counts; parameters tuned on validation
Onsets are the model's own. The class rule is Eq. 18-20 of muqlc/decode.py at 75 Hz, chunks are independent.
"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
import metrics_ipt  # noqa: E402
import note_decode_exp as nd  # noqa: E402
from bootstrap_readout_ckpt import counts as readout_counts  # noqa: E402
from note_residual_mert import item  # noqa: E402

FPS, WIN, MARGIN, CK = 75, 0.16, 0.08, "last_model"
DPLUS, DMINUS = (0, 40, 80), (0, 20, 40, 60)  # ms, grids of muqlc/decode.py
ETAS = [round(0.05 + 0.025 * i, 3) for i in range(37)]


def rule_scores(p, st, dp, dm):
    """A+ and A- [n, C] at onset frames st; p [C, T]. Same windows as decode.class_scores. A+ NaN = skip."""
    T = p.shape[1]; off = np.arange(-40, 41); e = 1e-9
    post = off[(off / FPS >= dp - e) & (off / FPS <= dp + WIN + e)]; pre = off[(off / FPS >= dm - WIN - e) & (off / FPS < dm - e)]
    ap = np.full((len(st), len(p)), np.nan); am = np.zeros((len(st), len(p)))
    for i, t in enumerate(st):
        j = t + post; j = j[j < T]
        if len(j) == 0 and (t + post[0] - (T - 1)) / FPS <= 0.06:
            j = np.array([T - 1])
        if len(j):
            ap[i] = p[:, j].max(1)
        k = t + pre; k = k[(k >= 0) & (k < T)]
        if len(k):
            am[i] = p[:, k].max(1)
    return ap, am


def greedy(e, g):  # sorted frame positions, 50 ms = 3 frames
    i = j = tp = 0
    while i < len(e) and j < len(g):
        if abs(e[i] - g[j]) <= 3:
            tp += 1; i += 1; j += 1
        elif e[i] < g[j]:
            i += 1
        else:
            j += 1
    return tp


def tune_eta(pos, sc, ok, refs):
    """pos: onset positions over all chunks (chunks 1000 apart); per class the eta with the best F1, ties as decode._tie_key."""
    eta, f1 = [], []
    for c, g in enumerate(refs):
        best = None
        for h in ETAS:
            e = pos[ok[:, c] & (sc[:, c] >= h)]; f = 2 * greedy(e, g) / max(len(e) + len(g), 1); key = (round(f, 10), -abs(h - 0.5), h)
            if best is None or key > best[0]:
                best = (key, h, f)
        eta.append(best[1]); f1.append(best[2])
    return eta, float(np.mean(f1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--out", required=True); a = ap.parse_args()
    D = {}
    for s in {"validation", a.split}:
        ch = nd.load_cache(a.run, CK, s); its = [item(c, False) for c in ch]; names = list(metrics_ipt.IPT_NAMES); C = len(names)
        st = [i["segs"][:, 0] for i in its]; pos = np.concatenate([x + 1000 * k for k, x in enumerate(st)])
        refs = [np.concatenate([i["ref"][c] + 1000 * k for k, i in enumerate(its)]).astype(int) for c in range(C)]
        sc = {"frame": np.concatenate([i["p"][:, x].T for i, x in zip(its, st)]), "vote": np.concatenate([i["v"] for i in its])}
        for d in DPLUS:  # frame-wise readout d ms after the onset
            sc["at", d] = np.concatenate([i["p"][:, np.minimum(x + d * FPS // 1000, i["p"].shape[1] - 1)].T for i, x in zip(its, st)])
        for dp, dm in itertools.product(DPLUS, DMINUS):
            r = [rule_scores(i["p"], x, dp / 1000, dm / 1000) for i, x in zip(its, st)]; sc[dp, dm] = tuple(np.concatenate(z) for z in zip(*r))
        D[s] = dict(pos=pos, refs=refs, sc=sc, n=len(ch))
    V, T = D["validation"], D[a.split]; allok = lambda x: np.ones(x.shape, bool); prm, out = {}, {}
    f, v, _, _ = readout_counts(a.run, CK, a.split); native = {"frame_fixed": f, "vote_fixed": v}

    def split_counts(sel):  # sel [n, C] bool -> [chunk, C, 3]
        r = np.zeros((T["n"], C, 3), int)
        for c in range(C):
            e, g = T["pos"][sel[:, c]], T["refs"][c]
            for k in range(T["n"]):
                x, y = e[(e >= 1000 * k) & (e < 1000 * k + 1000)], g[(g >= 1000 * k) & (g < 1000 * k + 1000)]; r[k, c] = greedy(x, y), len(y), len(x)
        return r

    for m in ("frame", "vote"):
        s = T["sc"][m]; out[m + "_fixed"] = split_counts(s > 0.5); tol = max(2, 3e-4 * native[m + "_fixed"][..., 1].sum())  # greedy matching / chunk edges; GOAT s42: 1 tp + 2 est of 11214 notes
        assert np.abs(out[m + "_fixed"] - native[m + "_fixed"]).sum() <= tol, (m, np.abs(out[m + "_fixed"] - native[m + "_fixed"]).sum())
        out[m + "_fixed"] = native[m + "_fixed"]
        for k in ([("at", d) for d in DPLUS] if m == "frame" else ["vote"]):
            eta, val = tune_eta(V["pos"], V["sc"][k], allok(V["sc"][k]), V["refs"])
            if m not in prm or val > prm[m]["val_ma"]:
                prm[m] = {"eta": eta, "val_ma": val, "delay_ms": k[1] if m == "frame" else None}; out[m + "_tuned"] = split_counts(T["sc"][k] >= np.array(eta))
    ok = lambda z: ~np.isnan(z[0]) & (np.nan_to_num(z[0], nan=-1) - 0.5 * z[1] >= MARGIN); best = None
    for dp, dm in itertools.product(DPLUS, DMINUS):
        z = V["sc"][dp, dm]; eta, val = tune_eta(V["pos"], np.nan_to_num(z[0], nan=-1), ok(z), V["refs"])
        if best is None or val > best["val_ma"]:
            best = {"dplus_ms": dp, "dminus_ms": dm, "eta": eta, "val_ma": val}
    z = T["sc"][best["dplus_ms"], best["dminus_ms"]]; prm["rule"] = best; out["rule_tuned"] = split_counts(ok(z) & (np.nan_to_num(z[0], nan=-1) >= np.array(best["eta"])))
    Path(a.out).write_text(json.dumps({"model": "A", "run": a.run, "split": a.split, "classes": names, "params": prm, "counts": {k: x.tolist() for k, x in out.items()}}))
    print(a.run, {k: "%.1f / %.1f" % (200 * x[..., 0].sum() / x[..., 1:].sum(), 100 * np.mean(2 * x[..., 0].sum(0) / np.maximum(x[..., 1:].sum((0, 2)), 1))) for k, x in out.items()}, "d+/d-", best["dplus_ms"], best["dminus_ms"], "frame delay", prm["frame"]["delay_ms"], flush=True)


if __name__ == "__main__":
    main()
