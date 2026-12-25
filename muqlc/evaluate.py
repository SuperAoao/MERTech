"""MuQ-LC evaluation on Tech99 validation/test.

1) Paper protocol (25 Hz, threshold 0.5, no post-processing): frame MI/MA for
   B0 (K=1, non-overlap), B1 (K=6, non-overlap) and B2 (B1 weights, 18 s / 6 s overlap).
2) Events: decoded by the onset run (train_onset.py output), 50 ms, one-to-one.
3) Our MERTech pipeline, for direct comparison with the MERTech-family runs:
   25 Hz probabilities (B2 activity, onset head) repeated to 75 Hz, split into the
   repo's 5 s test chunks, scored by metrics_ipt.run_full_validation_metrics:
   raw frame, PP frame (MERTech paper protocol) and extract_notes events.
   This is our re-scoring, not a number from the paper.

  python muqlc/evaluate.py --root runs/guzheng/muqlc_repro --seed 42
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    CLASS_NAMES, DATASET, NUM_CLASSES, REPO, MuQLC, event_f1, frame_f1, load_split, predict_recording,
)


def ours_protocol(recs, p25_list, r25_list):
    sys.path.insert(0, str(REPO / "function"))
    import metrics_ipt  # noqa: E402
    metrics_ipt.NUM_LABELS, metrics_ipt.IPT_NAMES = NUM_CLASSES, list(CLASS_NAMES)
    pi, ti, po, to = [], [], [], []
    for r, p25, r25 in zip(recs, p25_list, r25_list):
        if DATASET == "huqin":
            Y, O = r.tech75.astype(np.float32), r.onset75.astype(np.float32)
        else:
            cache = torch.load(str(Path(r_audio_path(r)).with_name(r.id + "_multi9898.pt")), weights_only=False)
            Y, O = np.asarray(cache["IPT_label"], np.float32), np.asarray(cache["onset_label"], np.float32)
        n75 = Y.shape[1]
        idx = np.minimum(np.arange(n75) // 3, len(p25) - 1)
        P = p25[idx].T.astype(np.float32); R = r25[idx][None].astype(np.float32)
        for s in range(0, n75, 375):
            e = min(n75, s + 375)
            pi.append(P[:, s:e]); ti.append(Y[:, s:e]); po.append(R[:, s:e]); to.append(O[:, s:e])
    b = metrics_ipt.run_full_validation_metrics(pi, ti, po, to, do_threshold_sweep=False)
    raw = b["ipt_default_thresholds"]["frame"]; ev = b["ipt_default_thresholds"]["event"]
    pp = b["prepost"]; pc = [float(x) for x in pp["per_class_frame_f1_after"]]
    f = lambda d: {k: float(v) for k, v in d.items()} if isinstance(d, dict) else [float(x) for x in d]
    return {"frame_raw": {"micro_f1": float(raw["micro_f1"]), "macro_f1": float(raw["macro_f1"]),
                          "per_class_f1": f(raw["per_class_f1"])},
            "frame_pp": {"micro_f1": float(pp["after"]["frame_f1"]), "macro_f1": float(np.mean(pc)),
                         "per_class_f1": dict(zip(CLASS_NAMES, pc))},
            "event_extract_notes": {"micro_f1": float(ev["micro_f1"]), "macro_f1": float(ev["macro_f1"]),
                                    "per_class_f1": f(ev["per_class_f1"])},
            "prepost_before": {k: float(v) for k, v in pp["before"].items() if np.isscalar(v)},
            "prepost_after": {k: float(v) for k, v in pp["after"].items() if np.isscalar(v)},
            "n_chunks": len(pi)}


def r_audio_path(r):
    from common import DATA_ROOT
    for split in ("train", "validation", "test"):
        p = DATA_ROOT / "data" / split / f"{r.id}.flac"
        if p.exists():
            return p
    raise FileNotFoundError(r.id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/guzheng/muqlc_repro")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_recs", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root); s = a.seed
    runs = {"B0": (root / f"B0_s{s}" / "best.pt", 1, None),
            "B1": (root / f"B1_s{s}" / "best.pt", 6, None),
            "B2": (root / f"B1_s{s}" / "best.pt", 6, 2)}
    res = {}
    splits = {k: load_split(k) for k in ("validation", "test")}
    if a.max_recs:
        splits = {k: v[: a.max_recs] for k, v in splits.items()}
    model = MuQLC().cuda().eval()
    loaded = None
    probs = {}
    for name, (ck, K, stride) in runs.items():
        if not ck.exists():
            print("skip", name, ck); continue
        if loaded != ck:
            model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"]); loaded = ck
        res[name] = {}
        for sp, recs in splits.items():
            ps = [predict_recording(model, r, K, stride) for r in recs]
            probs[(name, sp)] = ps
            res[name][sp] = frame_f1(ps, [r.y[: r.n_frames] for r in recs])
            m = res[name][sp]
            print(f"{name} {sp:10s} frame MA {100*m['macro_f1']:.2f} MI {100*m['micro_f1']:.2f}", flush=True)

    onset_dir = root / f"onset_s{s}"
    if (onset_dir / "pred_test.pkl").exists() and ("B2", "test") in probs:
        res["events"] = json.loads((onset_dir / "events.json").read_text())
        for sp in ("validation", "test"):
            pk = pickle.load(open(onset_dir / f"pred_{sp}.pkl", "rb"))
            recs = splits[sp]
            assert pk["ids"][: len(recs)] == [r.id for r in recs]
            if DATASET in ("eg", "csvtd", "goat"):
                continue  # 25 Hz frame scores only
            res.setdefault("ours_protocol_B2", {})[sp] = ours_protocol(recs, probs[("B2", sp)], pk["r"][: len(recs)])
            o = res["ours_protocol_B2"][sp]
            print(f"ours-protocol B2 {sp}: frame raw {100*o['frame_raw']['micro_f1']:.1f}/{100*o['frame_raw']['macro_f1']:.1f} "
                  f"PP {100*o['frame_pp']['micro_f1']:.1f}/{100*o['frame_pp']['macro_f1']:.1f} "
                  f"event(extract_notes) {100*o['event_extract_notes']['micro_f1']:.1f}/{100*o['event_extract_notes']['macro_f1']:.1f}")
    out = root / f"eval_s{s}.json"
    out.write_text(json.dumps(res, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
