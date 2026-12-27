"""5-fold CV splits for CCOM-HuQin (grouped by piece) and EG-Solo (aligned recordings; the gym clips are one song),
and GOAT (grouped by song, the 123 recordings of split_s42.json).

Same procedure as make_tech99_folds.py: groups of recordings are divided into 10 parts, random search (seed 42) for the
most even minutes and events per class; fold i: test = parts 2i, 2i+1; validation = part (2i+2) % 10; rest = train.
    python scripts/make_cv_folds.py huqin | eg | goat        -> data/splits/{huqin,eg_solo,goat}/cv5_s42_fold{0..4}.json
"""
import collections, csv, json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "function"))
ds = sys.argv[1]
if ds == "huqin":
    from config_huqin import HUQIN_CLASSES as NAMES, huqin_class
    from load_data_huqin import EXCERPTS_DIR, list_tracks, read_pt_rows
    ids = sorted(list_tracks()); D = ROOT / EXCERPTS_DIR
    unit = [t.split("/")[1].rsplit("-part", 1)[0] for t in ids]
    ev = [[huqin_class(r) for r in read_pt_rows(D / f"{t}-PT.csv")] for t in ids]; wav = [D / f"{t}.wav" for t in ids]
    out = ROOT / "data/splits/huqin"
elif ds == "goat":
    out = ROOT / "data/splits/goat"; GS = json.loads((out / "split_s42.json").read_text()); NAMES = GS["classes"]; R = ROOT / GS["dataset_root"]
    ids = sorted(GS["song_group"]); unit = [GS["song_group"][t] for t in ids]
    ev = [[int(float(r["technique"])) for r in csv.DictReader(open(R / f"tech_label/{t}.tsv"), delimiter="\t")] for t in ids]
    wav = [R / f"audio/{t}.wav" for t in ids]
else:
    NAMES = ["normal", "slide", "bend", "trill", "mute", "pull", "harmonic", "hammer", "tap"]
    out = ROOT / "data/splits/eg_solo"; R = ROOT / "datasets/EG_Solo"
    ids = sorted(k for k, v in json.loads((out / "eg_solo_offsets.json").read_text()).items() if v["keep"])
    unit = ["gym" if t.startswith("gym") else t for t in ids]
    ev = [[int(float(r["technique"])) for r in csv.DictReader(open(R / f"tech_label/{t}.tsv"), delimiter="\t")] for t in ids]
    wav = [R / f"audio/{t}.wav" for t in ids]
X = np.array([[sum(c == k for c in e) for k in range(len(NAMES))] + [sf.info(str(w)).duration / 60] for e, w in zip(ev, wav)])
us = sorted(set(unit)); ui = np.array([us.index(u) for u in unit]); U = np.zeros((len(us), X.shape[1])); np.add.at(U, ui, X)
rng = np.random.default_rng(42); base = np.arange(len(us)) % 10; target = U.sum(0) / 10; best = (np.inf, None)
for _ in range(100000):
    g = rng.permutation(base); S = np.zeros((10, U.shape[1])); np.add.at(S, g, U)
    s = (np.minimum(np.abs(S - target) / target, 2) ** 2).sum() + 2 * (S == 0).sum()
    if s < best[0]:
        best = (s, g.copy())
g = best[1][ui]; seen = []
for k in range(5):
    m = {"test": [2 * k, 2 * k + 1], "validation": [(2 * k + 2) % 10]}
    m["train"] = [x for x in range(10) if x not in m["test"] + m["validation"]]
    d = {"description": f"{ds} 5-fold CV, fold {k}, scripts/make_cv_folds.py seed 42"}
    if ds == "eg":
        d["label_offsets"] = "data/splits/eg_solo/eg_solo_offsets.json"
    if ds == "goat":
        d.update({k_: GS[k_] for k_ in ("dataset_root", "classes", "song_group")})
    for s in ("train", "validation", "test"):
        idx = [i for i in range(len(ids)) if g[i] in m[s]]
        d[f"{s}_tracks"] = [ids[i] for i in idx]
        d[f"{s}_stats"] = {"n": len(idx), "minutes": round(X[idx, -1].sum(), 1), "events": dict(zip(NAMES, X[idx, :-1].sum(0).astype(int).tolist()))}
        print(k, s, d[f"{s}_stats"])
    u = {s: {unit[ids.index(t)] for t in d[f"{s}_tracks"]} for s in ("train", "validation", "test")}
    assert not (u["train"] & u["test"] or u["train"] & u["validation"] or u["validation"] & u["test"]); seen += d["test_tracks"]
    (out / f"cv5_s42_fold{k}.json").write_text(json.dumps(d, indent=1, ensure_ascii=False))
assert sorted(seen) == ids; print(ds, len(ids), "recordings,", len(us), "units")
