"""Piece-disjoint train/validation/test split for CCOM-HuQin Excerpts (no official split).

All parts of a piece, and all instrument versions of a piece, go to the same side.
Target ~70/15/15 by duration. Random search (seed 42) over piece assignments, scored by:
  duration deviation from 15% for val and test,
  penalty for classes with too few events in val/test (want >= 10% of a class's events, min 1),
  penalty for instrument families missing from test,
  penalty when train holds < 50% of a class's events.
Writes data/splits/huqin/huqin_piece_split_s42.json.
"""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "function"))
from config_huqin import HUQIN_CLASSES, huqin_class  # noqa: E402
from load_data_huqin import EXCERPTS_DIR, list_tracks, read_pt_rows  # noqa: E402

FAMILY = {"Erhu-1": "erhu", "Erhu-2": "erhu", "Erhu-3": "erhu", "Gaohu": "erhu", "Zhonghu": "erhu",
          "SopranoBanhu": "banhu", "AltoBanhu": "banhu", "TenorBanhu": "banhu", "BassBanhu": "banhu",
          "Zhuihu": "zhuihu"}


def main(seed=42, iters=200000):
    tracks = list_tracks()
    piece_of = {t: t.split("/")[1].rsplit("-part", 1)[0] for t in tracks}
    info = collections.defaultdict(lambda: {"dur": 0.0, "cls": collections.Counter(), "fam": set(), "tracks": []})
    for t in tracks:
        p = info[piece_of[t]]
        p["dur"] += sf.info(str(EXCERPTS_DIR / f"{t}.wav")).duration
        p["fam"].add(FAMILY[t.split("/")[0]])
        p["tracks"].append(t)
        for r in read_pt_rows(EXCERPTS_DIR / f"{t}-PT.csv"):
            p["cls"][huqin_class(r)] += 1
    pieces = sorted(info)
    tot_d = sum(info[p]["dur"] for p in pieces)
    tot_c = collections.Counter()
    for p in pieces:
        tot_c.update(info[p]["cls"])
    fams = set(FAMILY.values())

    def score(assign):
        s = 0.0
        for side in ("validation", "test"):
            ps = [p for p in pieces if assign[p] == side]
            d = sum(info[p]["dur"] for p in ps) / tot_d
            s += 10 * abs(d - 0.15)
            c = collections.Counter()
            for p in ps:
                c.update(info[p]["cls"])
            for k in range(len(HUQIN_CLASSES)):
                want = max(1, round(0.1 * tot_c[k]))
                s += max(0, want - c[k]) / want
            if side == "test":
                tr = collections.Counter()
                for p in pieces:
                    if assign[p] == "train":
                        tr.update(info[p]["cls"])
                for k in range(len(HUQIN_CLASSES)):  # train should hold >= half of every class
                    s += 5 * max(0, 0.5 * tot_c[k] - tr[k]) / max(tot_c[k], 1)
                f = set().union(*[info[p]["fam"] for p in ps]) if ps else set()
                s += len(fams - f)
        return s

    rng = random.Random(seed)
    best, best_s = None, 1e9
    for _ in range(iters):
        a = {p: rng.choices(["train", "validation", "test"], [0.7, 0.15, 0.15])[0] for p in pieces}
        sc = score(a)
        if sc < best_s:
            best, best_s = a, sc
    out = {"description": "CCOM-HuQin Excerpts, piece-disjoint ~70/15/15 by duration, random search seed %d" % seed,
           "seed": seed, "score": best_s, "classes": HUQIN_CLASSES}
    for side in ("train", "validation", "test"):
        ps = [p for p in pieces if best[p] == side]
        c = collections.Counter()
        for p in ps:
            c.update(info[p]["cls"])
        out[f"{side}_tracks"] = sorted(t for p in ps for t in info[p]["tracks"])
        out[f"{side}_stats"] = {"pieces": ps, "minutes": round(sum(info[p]["dur"] for p in ps) / 60, 2),
                                "families": sorted(set().union(*[info[p]["fam"] for p in ps])) if ps else [],
                                "class_counts": {HUQIN_CLASSES[k]: c[k] for k in range(len(HUQIN_CLASSES))}}
    path = ROOT / "data" / "splits" / "huqin" / f"huqin_piece_split_s{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for side in ("train", "validation", "test"):
        st = out[f"{side}_stats"]
        print(side, len(out[f"{side}_tracks"]), "tracks", st["minutes"], "min", st["families"], st["class_counts"])
    print("score", best_s, "->", path)


if __name__ == "__main__":
    main()
