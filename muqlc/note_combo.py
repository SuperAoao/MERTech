"""Vote + NoteHead combination on MuQ-LC, and per-event data for the "where does NoteHead win" analysis.

Uses a finished muqlc/note_head.py run (<run>/note_head_s<seed>/best.pt, result.json). No training.

  combination  p = w * NoteHead + (1 - w) * vote (seg_active mean of MuQ-LC frame probs),
               w in W_GRID; for each w the per-class thresholds eta_c are tuned on validation exactly as in
               note_head.py; w is chosen by validation event MA (ties -> smaller w, i.e. closer to voting).
               Test is evaluated once with the chosen w and eta.
  analysis     for every test reference event (time, class): note duration (to the next distinct reference
               onset, capped at MAX_SEG), and whether vote / NoteHead / combination detect it (same class,
               |dt| <= 50 ms; greedy, close to the one-to-one metric). Plus false-positive counts per class.

    python muqlc/note_combo.py --run runs/guzheng/muqlc_repro/onset_s42 --seed 42
Output: <run>/note_head_s<seed>/combo.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES, FPS, NUM_CLASSES, event_f1, load_split  # noqa: E402
from note_head import (MAX_SEG, NoteHead, cand_segments, decide, frame_feats, note_probs,  # noqa: E402
                       tune_eta, vote_probs)

W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def sub(m):
    return float(np.mean([v for k, v in m["per_class_f1"].items() if k != "tremolo"]))


def detected(refs, ests, tol=0.05):
    """Per reference event: matched by an estimate of the same class within tol (greedy one-to-one)."""
    out = []
    for c in range(NUM_CLASSES):
        et = sorted(t for t, k in ests if k == c); used = [False] * len(et)
        for t, k in refs:
            if k != c:
                continue
            hit = False
            for j, e in enumerate(et):
                if not used[j] and abs(e - t) <= tol:
                    used[j] = hit = True
                    break
            out.append((t, c, hit))
    n_fp = [sum(1 for t, k in ests if k == c) - sum(1 for _, cc, h in out if cc == c and h) for c in range(NUM_CLASSES)]
    return out, n_fp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    run = Path(a.run); hd = run / f"note_head_s{a.seed}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prm = json.loads((run / "decoder.json").read_text())

    data = {}
    for s in ("validation", "test"):
        recs = load_split(s)
        cache = pickle.load(open(run / "cache" / f"{s}.pkl", "rb"))
        pred = pickle.load(open(run / f"pred_{s}.pkl", "rb"))
        assert [r.id for r in recs] == [c["id"] for c in cache], s
        items = []
        for k, (r, c) in enumerate(zip(recs, cache)):
            taus, segs = cand_segments(pred["r"][k], r.n_frames, prm)
            items.append({"id": r.id, "feat": frame_feats(c, r.n_frames), "refs": r.onsets, "n": r.n_frames,
                          "p": c["p"][:r.n_frames], "taus": taus, "segs": segs})
        data[s] = items

    model = NoteHead(data["validation"][0]["feat"].shape[1], NUM_CLASSES).to(dev)
    model.load_state_dict(torch.load(hd / "best.pt", map_location=dev)); model.eval()
    for s in data:
        for it in data[s]:
            it["pn"] = note_probs(model, it["feat"], it["segs"], dev)
            it["pv"] = vote_probs(it["p"], it["segs"])

    def run_w(split, w, eta=None):
        cands = [(i["taus"], i["segs"], w * i["pn"] + (1 - w) * i["pv"], i["n"]) for i in data[split]]
        refs = [i["refs"] for i in data[split]]
        if eta is None:
            eta, _ = tune_eta(cands, refs)
        ests = [decide(t, s, p, eta, n) for t, s, p, n in cands]
        return event_f1(refs, ests), eta, ests

    grid = {}
    for w in W_GRID:
        mv, eta, _ = run_w("validation", w)
        grid[w] = (mv, eta)
        print(f"w={w:.2f}  val MI/MA/MA-T {100*mv['micro_f1']:.1f}/{100*mv['macro_f1']:.1f}/{100*sub(mv):.1f}", flush=True)
    w_best = max(W_GRID, key=lambda w: (round(grid[w][0]["macro_f1"], 6), -w))

    res = {"run": str(run), "seed": a.seed, "w_grid": W_GRID, "w_chosen": w_best,
           "val_grid": {str(w): {**grid[w][0], "ma_t": sub(grid[w][0])} for w in W_GRID}}
    ests_test = {}
    for name, w in (("vote", 0.0), ("note_head", 1.0), ("combo", w_best)):
        mv, eta = grid[w]
        mt, _, ests = run_w("test", w, eta)
        res[name] = {"w": w, "eta": eta, "validation": {**mv, "ma_t": sub(mv)}, "test": {**mt, "ma_t": sub(mt)}}
        ests_test[name] = ests
        print(f"{name:9s} w={w:.2f}  test MI/MA/MA-T {100*mt['micro_f1']:.1f}/{100*mt['macro_f1']:.1f}/{100*sub(mt):.1f}"
              f"  val MA {100*mv['macro_f1']:.1f}", flush=True)

    # per-event analysis data (test)
    events = []; fp = {k: np.zeros(NUM_CLASSES, int) for k in ests_test}
    for k, it in enumerate(data["test"]):
        on = sorted(set(round(t, 3) for t, _ in it["refs"]))
        nxt = {t: (on[i + 1] if i + 1 < len(on) else it["n"] / FPS) for i, t in enumerate(on)}
        hits = {}
        for name in ests_test:
            d, f = detected(it["refs"], ests_test[name][k]); fp[name] += np.array(f)
            hits[name] = {(round(t, 3), c): h for t, c, h in d}
        for t, c in it["refs"]:
            key = (round(t, 3), c)
            events.append({"rec": it["id"], "t": float(t), "cls": CLASS_NAMES[c],
                           "dur": float(min(nxt[round(t, 3)] - t, MAX_SEG / FPS)),
                           **{n: bool(hits[n][key]) for n in hits}})
    res["test_events"] = events
    res["test_fp"] = {n: dict(zip(CLASS_NAMES, v.tolist())) for n, v in fp.items()}
    (hd / "combo.json").write_text(json.dumps(res, indent=1))
    print("->", hd / "combo.json")


if __name__ == "__main__":
    main()
