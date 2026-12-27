"""Folders with the layout of datasets/Guzheng_Tech99 for each CV fold, as links (load_data.py reads folders, not split files).

    python scripts/make_tech99_cv_links.py        -> datasets/Guzheng_Tech99_cv/fold{0..4}/Guzheng_Tech99/{data,labels}/{train,validation,test}
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; SRC = ROOT / "datasets/Guzheng_Tech99"
for k in range(5):
    sp = json.loads((ROOT / f"data/splits/tech99/cv5_s42_fold{k}.json").read_text()); seen = []
    for s in ("train", "validation", "test"):
        for kind, names in (("data", ("{}.flac", "{}_multi9898.pt")), ("labels", ("{}.csv",))):
            d = ROOT / f"datasets/Guzheng_Tech99_cv/fold{k}/Guzheng_Tech99/{kind}/{s}"; d.mkdir(parents=True, exist_ok=True)
            for t in sp[f"{s}_tracks"]:
                for n in names:
                    (src,) = (SRC / kind).glob("*/" + n.format(t)); dst = d / n.format(t)
                    if not dst.is_symlink():
                        dst.symlink_to(src.resolve())
            assert len(list(d.iterdir())) == len(names) * len(sp[f"{s}_tracks"]), d
        seen += sp[f"{s}_tracks"]
    assert len(seen) == len(set(seen)) == 99, k
print("5 folds linked")
