#!/usr/bin/env python
"""MERT: frame-wise (onset frame), NoteHead and correction head at 0.5 and with validation-tuned class thresholds (experiments/plan_0102_two_regimes.md).

    python scripts/two_regimes_mert.py --dataset goat --seed 42 --out x.json      counts per recording; rule and vote are taken from the stored files of 4.32
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "function")]
import note_decode_exp as nd  # noqa: E402
import note_residual_mert as N  # noqa: E402
import metrics_ipt  # noqa: E402
from bootstrap_readout import f1s  # noqa: E402
from cross_rule_mert import greedy, tune_eta  # noqa: E402


@torch.no_grad()
def note_probs(model, its, C):
    model.eval(); q = []
    for i in range(0, len(its), N.BATCH):
        b = its[i:i + N.BATCH]
        if sum(len(x["segs"]) for x in b):
            x, segs, v, _ = N.collate(b); q.append(torch.sigmoid(model(x, segs, v)).cpu().numpy())
    return np.concatenate(q) if q else np.zeros((0, C), np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--seed", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); torch.set_num_threads(4)
    ds = "huqin_fixed" if a.dataset == "huqin" else a.dataset; run, name, _ = [j for j in N.jobs()[ds] if str(j[2]) == a.seed][0]
    old = json.loads((ROOT / f"runs/cross_readout/A_{a.dataset}_s{a.seed}.json").read_text()); assert old["run"] == run and old["split"] == "test"
    cnt = {k: np.array(old["counts"][k]) for k in ("frame_fixed", "vote_fixed", "vote_tuned", "rule_tuned")}; prm = {k: old["params"][k] for k in ("vote", "rule")}
    D, heads = {}, {}
    for s in ("validation", "test"):
        ch = nd.load_cache(ROOT / run, N.CK, s); names = list(metrics_ipt.IPT_NAMES); C = len(names); its = [N.item(c, False) for c in ch]; st = [i["segs"][:, 0] for i in its]
        if not heads:
            for k, ctx in (("note_head", False), ("correction", True)):
                f = ROOT / f"runs/nh_mert/{name}{'' if ctx else '_nh'}"; assert json.loads(Path(f"{f}.json").read_text())["run"] == run
                m = N.Correction(ch[0]["feat"].shape[1], C, ctx=ctx).to(N.DEV); m.load_state_dict(torch.load(f"{f}.pt", map_location=N.DEV)); heads[k] = m
        D[s] = {"n": len(ch), "pos": np.concatenate([x + 1000 * k for k, x in enumerate(st)]), "refs": [np.concatenate([i["ref"][c] + 1000 * k for k, i in enumerate(its)]).astype(int) for c in range(C)],
                "sc": {"frame": np.concatenate([i["p"][:, x].T for i, x in zip(its, st)]), "vote": np.concatenate([i["v"] for i in its]), **{k: note_probs(m, its, C) for k, m in heads.items()}}}
    V, T = D["validation"], D["test"]; assert names == old["classes"]

    def split_counts(sel):
        r = np.zeros((T["n"], C, 3), int)
        for c in range(C):
            e, g = T["pos"][sel[:, c]], T["refs"][c]; eb, gb = np.searchsorted(e, 1000 * np.arange(T["n"] + 1)), np.searchsorted(g, 1000 * np.arange(T["n"] + 1))
            for k in range(T["n"]):
                x, y = e[eb[k]:eb[k + 1]], g[gb[k]:gb[k + 1]]; r[k, c] = greedy(x, y), len(y), len(x)
        return r

    for k in ("frame", "vote", "note_head", "correction"):
        eta, val = tune_eta(V["pos"], V["sc"][k], np.ones(V["sc"][k].shape, bool), V["refs"]); x = split_counts(T["sc"][k] >= np.array(eta))
        if k == "vote":
            assert eta == prm["vote"]["eta"] and (x == cnt["vote_tuned"]).all(), "tuned vote not reproduced"
        else:
            cnt[k + "_tuned"] = x; prm[k] = {"eta": eta, "val_ma": val}
    for k, m in heads.items():
        cnt[k + "_fixed"] = N.slow_counts(ch, N.predict(m, its))
    sub = N.sub_index(names); st = json.loads((ROOT / "experiments/analysis/note_residual_mert_test.json").read_text())["datasets"][ds]["methods"]; si = N.SEEDS.index(int(a.seed))
    for k, w in (("frame", "frame"), ("vote", "vote"), ("note_head", "note_head"), ("correction", "correction")):
        got = f1s(cnt[k + "_fixed"].sum(0)[None], sub)
        for q in ("MI", "MA", "SUB"):
            assert abs(float(got[q][0]) - st[w][q][si]) < 1e-9, (k, q, float(got[q][0]), st[w][q][si])
    t, ids, grp = N.tracks(ds, run, name, ch, names); X = {k: np.stack([x[t == i].sum(0) for i in range(len(ids))]) for k, x in cnt.items()}
    Path(a.out).write_text(json.dumps({"model": "A", "run": run, "split": "test", "classes": names, "tracks": ids, "groups": list(grp), "params": prm, "counts": {k: x.tolist() for k, x in X.items()}}))
    print("CHECKED", a.dataset, a.seed, {k: "%.1f / %.1f / %.1f" % tuple(100 * float(f1s(x.sum(0)[None], sub)[q][0]) for q in ("MI", "MA", "SUB")) for k, x in X.items()}, flush=True)


if __name__ == "__main__":
    main()
