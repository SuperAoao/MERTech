"""One test of the learnable correction on the vote (experiments/plan_1227_vote_residual.md). Nothing is tuned here.

    MUQLC_DATASET=goat python muqlc/note_residual_test.py --roots runs/goat/muqlc --heads runs/nh_ctx/goat --split test --out <x.json>
    MUQLC_DATASET=huqin python muqlc/note_residual_test.py --roots runs/cv3d/huqin/fold0=<split json> ... --heads runs/nh_ctx/huqin_cv ...
    python muqlc/note_residual_test.py --combine <tech99.json> <huqin.json> <csvtd.json> <goat.json> --out <mean.json>
The vote, NoteHead (and for validation also the correction head) must reproduce their stored results.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from bootstrap_note import counts, scores  # noqa: E402
from common import CLASS_NAMES, NUM_CLASSES, SUB_NAME, load_split  # noqa: E402
from note_head import NoteHead, cand_segments, decide, frame_feats, note_probs, vote_probs  # noqa: E402
from note_head_ctx import VARIANTS, CtxHead  # noqa: E402

SEEDS = [42, 123, 3407, 2026, 2027]
M = ("decoder", "vote", "note_head", "all_res")
PAIRS = (("all_res", "vote"), ("all_res", "note_head"), ("note_head", "vote"))


def summary(d, obs):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(obs), "ci95": [float(lo), float(hi)], "p_two_sided": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))}


def show(tag, r):
    print(f"{tag}: {100*r['diff']:+.2f} [{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}] p {r['p_two_sided']:.4f}", flush=True)


def compare(C, n, seed):  # C {method: [seed, track, class, 3]}
    T = C["vote"].shape[1]; rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(r, minlength=T) for r in rng.integers(0, T, size=(n, T))])
    obs = {m: scores(C[m].sum(1)) for m in M}; bs = {m: scores(np.einsum("bt,stcm->bscm", w, C[m])) for m in M}
    draws = {f"{x}-{y}:{k}": (bs[x][k] - bs[y][k]).mean(1) for x, y in PAIRS for k in ("MI", "MA", SUB_NAME)}
    ob = {f"{x}-{y}:{k}": (obs[x][k] - obs[y][k]).mean() for x, y in PAIRS for k in ("MI", "MA", SUB_NAME)}
    return obs, {k: summary(draws[k], ob[k]) for k in draws}, draws


def combine(a):
    J = [json.loads(Path(f).read_text()) for f in a.combine]; out = {}
    for part in ("", "_clean"):
        for x, y in PAIRS:
            ds = []
            for i, (f, j) in enumerate(zip(a.combine, J)):
                z = np.load(f.replace(".json", ".npz")); ds.append(z[f"{x}-{y}:{j['sub_name']}{part}"])
            o = [j["pairs" + part][f"{x}-{y}:{j['sub_name']}"]["diff"] for j in J]
            r = summary(np.mean(ds, 0), np.mean(o)); r["per_dataset"] = o; out[f"{x}-{y}{part}"] = r; show(f"mean of {len(J)} {x}-{y}{part}", r)
    Path(a.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+"); ap.add_argument("--heads"); ap.add_argument("--split", default="test")
    ap.add_argument("--exclude", help="JSON list of recording ids left out in the *_clean analysis")
    ap.add_argument("--combine", nargs="+"); ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--boot_seed", type=int, default=0, help="different per dataset, so that --combine averages independent draws")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.combine:
        return combine(a)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(2)
    ids, C = [], {m: [[] for _ in SEEDS] for m in M}
    for ri, job in enumerate(a.roots):
        root, _, sp = job.partition("=")
        if sp:
            common.SPLIT_JSON = sp
        recs = load_split(a.split); ids += [r.id for r in recs]
        for si, s in enumerate(SEEDS):
            run = Path(root) / f"onset_s{s}"; hd = run / f"note_head_s{s}"
            prm = json.loads((run / "decoder.json").read_text()); cb = json.loads((hd / "combo.json").read_text())
            nj = json.loads((Path(a.heads) / f"{ri}_s{s}_all_res.json").read_text())
            cache = pickle.load(open(run / "cache" / f"{a.split}.pkl", "rb")); pred = pickle.load(open(run / f"pred_{a.split}.pkl", "rb"))
            assert [r.id for r in recs] == [c["id"] for c in cache]
            d = cache[0]["wins"][0][2].shape[-1]
            old = NoteHead(d, NUM_CLASSES).to(dev); old.load_state_dict(torch.load(hd / "best.pt", map_location=dev)); old.eval()
            new = CtxHead(d, NUM_CLASSES, *VARIANTS["all_res"]).to(dev)
            new.load_state_dict(torch.load(Path(a.heads) / f"{ri}_s{s}_all_res.pt", map_location=dev)); new.eval()
            eta = {"vote": cb["vote"]["eta"], "note_head": cb["note_head"]["eta"], "all_res": nj["eta"]}; per = {m: [] for m in M}
            for k, (r, c) in enumerate(zip(recs, cache)):
                taus, segs = cand_segments(pred["r"][k], r.n_frames, prm); x = frame_feats(c, r.n_frames)
                p = {"vote": vote_probs(c["p"][:r.n_frames], segs).astype(np.float32), "note_head": note_probs(old, x, segs, dev)}
                with torch.no_grad():
                    p["all_res"] = torch.sigmoid(new(torch.from_numpy(x).to(dev).float(), torch.from_numpy(segs).to(dev),
                                                     torch.from_numpy(p["vote"]).to(dev))).cpu().numpy() if len(segs) else p["note_head"]
                per["decoder"].append(counts(r.onsets, pred["events"][k]))
                for m in M[1:]:
                    per[m].append(counts(r.onsets, decide(taus, segs, p[m], eta[m], r.n_frames)))
            want = {"vote": cb["vote"][a.split]["macro_f1"], "note_head": cb["note_head"][a.split]["macro_f1"]}
            if a.split == "validation":
                want["all_res"] = nj["val"]["macro_f1"]
            for m, v in want.items():
                got = scores(np.stack(per[m]).sum(0))["MA"]; assert abs(got - v) < 1e-3, (root, s, m, got, v)
            for m in M:
                C[m][si].append(np.stack(per[m]))
        print("done", root, flush=True)
    assert len(set(ids)) == len(ids)
    C = {m: np.stack([np.concatenate(x) for x in C[m]]) for m in M}
    ex = set(json.loads(Path(a.exclude).read_text())) if a.exclude else set(); keep = np.array([i not in ex for i in ids])
    obs, pairs, draws = compare(C, a.n, a.boot_seed); _, pc, dc = compare({m: C[m][:, keep] for m in M}, a.n, a.boot_seed)
    f1 = lambda x: 2 * x[..., 0].sum(1) / np.maximum(x[..., 1:].sum((1, 3)), 1)
    res = {"sub_name": SUB_NAME, "split": a.split, "n_tracks": len(ids), "n_clean": int(keep.sum()), "seeds": SEEDS,
           "per_seed": {m: {k: v.tolist() for k, v in obs[m].items()} for m in M},
           "per_class_f1": {m: dict(zip(CLASS_NAMES, f1(C[m]).mean(0).tolist())) for m in M},
           "precision_recall_micro": {m: [float((C[m][..., 0].sum((1, 2)) / np.maximum(C[m][..., i].sum((1, 2)), 1)).mean()) for i in (2, 1)] for m in M},
           "pairs": pairs, "pairs_clean": pc, "tracks": ids}
    Path(a.out).write_text(json.dumps(res, indent=1))
    np.savez(a.out.replace(".json", ".npz"), **draws, **{k + "_clean": v for k, v in dc.items()})
    for m in M:
        print(m, " ".join(f"{k} {100*np.mean(v):.1f}" for k, v in obs[m].items()), "P/R %.1f/%.1f" % tuple(100 * v for v in res["precision_recall_micro"][m]),
              {c: round(100 * v, 1) for c, v in res["per_class_f1"][m].items()})
    for tag, q in (("", pairs), (f" clean n={keep.sum()}", pc)):
        for k, r in q.items():
            show(f"{SUB_NAME}{tag} {k}", r)


if __name__ == "__main__":
    main()
