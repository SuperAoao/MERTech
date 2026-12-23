"""5-fold recording-level cross-validation split of Guzheng_Tech99 (99 recordings).

The recordings are divided into 10 groups of 9-10. Random search (seed 42) picks the partition whose groups are
most even in minutes and in events per class (rare classes count as much as frequent ones). Only labels and
durations are used. Fold i: test = groups 2i, 2i+1; validation = group (2i+2) % 10; train = the other 7 groups.
Every recording is a test recording exactly once. Writes data/splits/tech99/cv5_s42_fold{0..4}.json.
"""
import csv, glob, json
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["vibrato", "plucks", "UP", "DP", "glissando", "tremolo", "PN"]
T = {"chanyin": 0, "boxian": 1, "shanghua": 2, "xiahua": 3, "huazhi": 4, "guazou": 4, "lianmo": 4, "liantuo": 4,
     "yaozhi": 5, "dianyin": 6}
files = sorted(glob.glob(str(ROOT / "datasets/Guzheng_Tech99/labels/*/*.csv")), key=lambda f: int(Path(f).stem))
ids = [Path(f).stem for f in files]
X = np.zeros((len(ids), 8))
for i, f in enumerate(files):
    for r in csv.DictReader(open(f)):
        X[i, T[r["IPT"]]] += 1
    X[i, 7] = sf.info(f.replace("/labels/", "/data/").replace(".csv", ".flac")).duration / 60
assert len(set(ids)) == 99
rng = np.random.default_rng(42)
base = np.arange(99) % 10
target = X.sum(0) / 10
best = (np.inf, None)
for _ in range(100000):
    g = rng.permutation(base)
    S = np.zeros((10, 8)); np.add.at(S, g, X)
    # capped at 2x so one recording with many events cannot dominate; empty classes are penalised
    s = (np.minimum(np.abs(S - target) / target, 2) ** 2).sum() + 2 * (S == 0).sum()
    if s < best[0]:
        best = (s, g.copy())
g = best[1]
out = ROOT / "data/splits/tech99"; out.mkdir(parents=True, exist_ok=True)
for k in range(5):
    m = {"test": [2 * k, 2 * k + 1], "validation": [(2 * k + 2) % 10]}
    m["train"] = [x for x in range(10) if x not in m["test"] + m["validation"]]
    d = {"description": f"Tech99 5-fold CV, fold {k}, scripts/make_tech99_folds.py seed 42"}
    for s in ("train", "validation", "test"):
        idx = [i for i in range(99) if g[i] in m[s]]
        d[f"{s}_tracks"] = [ids[i] for i in idx]
        d[f"{s}_stats"] = {"n": len(idx), "minutes": round(X[idx, 7].sum(), 1),
                           "events": dict(zip(NAMES, X[idx, :7].sum(0).astype(int).tolist()))}
        print(k, s, d[f"{s}_stats"])
    (out / f"cv5_s42_fold{k}.json").write_text(json.dumps(d, indent=1))
