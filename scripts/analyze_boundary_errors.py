#!/usr/bin/env python
"""Boundary error analysis for IPT frame predictions.

For a trained run, predicts the IPT frame activations on one split, then
splits every frame-level error (FP / FN at the default frame threshold) by its
distance to the nearest ground-truth boundary of the same class (a 0->1 or
1->0 transition in that chunk). Distance 0 = the frame right next to a
boundary.

It also reports an oracle upper bound: frame micro / macro F1 if every error
within <= k frames of a boundary were corrected. That bounds how much frame
F1 a perfect boundary fix (e.g. a better pyramid fusion) could add.

  python scripts/analyze_boundary_errors.py --run runs/guzheng/<run> [--split validation]

Writes experiments/analysis/boundary_errors/<run_name>__<ckpt>__<split>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    _is_huqin_dataset,
    apply_experiment_config,
    find_best_checkpoint,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load  # noqa: E402
from metrics_ipt import IPT_NAMES, evaluate_ipt_chunks  # noqa: E402
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

# Distance bins in frames (MERT 75 Hz: 1 frame = 13.3 ms).
BINS = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 15), (16, None)]
ORACLE_K = [0, 1, 3, 7, 15]


def boundary_distance(tar_row: np.ndarray) -> np.ndarray:
    """Per-frame distance (frames) to the nearest label transition; inf if none."""
    t = tar_row.shape[0]
    trans = np.nonzero(tar_row[1:] != tar_row[:-1])[0]  # boundary between trans and trans+1
    if trans.size == 0:
        return np.full(t, np.inf)
    idx = np.arange(t)[:, None]
    left = trans[None, :]          # frame just before the boundary
    right = trans[None, :] + 1     # frame just after the boundary
    d = np.minimum(np.abs(idx - left), np.abs(idx - right))
    return d.min(axis=1).astype(np.float64)


def f1(tp, fp, fn):
    tp, fp, fn = float(tp), float(fp), float(fn)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def predict(run_dir: Path, ckpt: Path, split: str):
    cfg = resolve_config_for_run(run_dir)
    apply_experiment_config(cfg, run_dir=str(run_dir))
    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    load_sslnet_state_dict(model, ckpt)
    model.eval()
    if _is_huqin_dataset(config_mod.DATASET):
        from load_data_huqin import load_huqin_split
        X, Y, _, Y_o = load_huqin_split(split, config_mod.SPLIT_FILE, pad_chunks=False)
    else:
        root = config_mod.dataset_dir()
        X, Y, _, Y_o, _, _ = load(str(Path(root) / "data"), str(Path(root) / "labels"), [split], None, None)
    proc = Wav2Vec2FeatureExtractor.from_pretrained(config_mod.URL, trust_remote_code=True)
    preds, tars, pon, ton = [], [], [], []
    with torch.no_grad():
        for i, x in enumerate(X):
            data = proc(x, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt")[
                "input_values"
            ].float().to(config_mod.device)
            ipt, _, onset = model(data)
            t_len = Y[i].shape[-1]
            preds.append(torch.sigmoid(ipt.squeeze(0)).cpu().numpy()[:, :t_len])
            pon.append(torch.sigmoid(onset.squeeze(0)).cpu().numpy()[:, :t_len])
            tars.append(np.asarray(Y[i][:, :t_len], dtype=np.float32))
            ton.append(np.asarray(Y_o[i][:, :t_len], dtype=np.float32))
    return preds, tars, pon, ton


def analyze(preds, tars, frame_th: float):
    C = tars[0].shape[0]
    nb = len(BINS)
    tp = np.zeros(C, np.int64)
    fp_bin = np.zeros((C, nb), np.int64)
    fn_bin = np.zeros((C, nb), np.int64)
    pos_bin = np.zeros((C, nb), np.int64)   # ground-truth positive frames per bin
    frames_bin = np.zeros(nb, np.int64)     # all class-frames per bin
    oracle_fp = {k: np.zeros(C, np.int64) for k in ORACLE_K}
    oracle_fn = {k: np.zeros(C, np.int64) for k in ORACLE_K}
    oracle_tp_add = {k: np.zeros(C, np.int64) for k in ORACLE_K}
    for p, t in zip(preds, tars):
        pb = p >= frame_th
        tb = t >= 0.5
        for c in range(C):
            d = boundary_distance(tb[c].astype(np.int8))
            fp = pb[c] & ~tb[c]
            fn = ~pb[c] & tb[c]
            tp[c] += int((pb[c] & tb[c]).sum())
            for j, (lo, hi) in enumerate(BINS):
                m = d >= lo if hi is None else (d >= lo) & (d <= hi)
                fp_bin[c, j] += int((fp & m).sum())
                fn_bin[c, j] += int((fn & m).sum())
                pos_bin[c, j] += int((tb[c] & m).sum())
                frames_bin[j] += int(m.sum())
            for k in ORACLE_K:
                near = d <= k
                oracle_fp[k][c] += int((fp & ~near).sum())
                oracle_fn[k][c] += int((fn & ~near).sum())
                oracle_tp_add[k][c] += int((fn & near).sum())
    fp_c = fp_bin.sum(1)
    fn_c = fn_bin.sum(1)
    out = {
        "frame_th": frame_th,
        "classes": list(IPT_NAMES[:C]),
        "bins": [f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi is not None else f">={lo}") for lo, hi in BINS],
        "frame_micro_f1": f1(tp.sum(), fp_c.sum(), fn_c.sum()),
        "frame_macro_f1": float(np.mean([f1(tp[c], fp_c[c], fn_c[c]) for c in range(C)])),
        "per_class_f1": [f1(tp[c], fp_c[c], fn_c[c]) for c in range(C)],
        "tp": tp.tolist(),
        "fp_by_bin": fp_bin.tolist(),
        "fn_by_bin": fn_bin.tolist(),
        "pos_by_bin": pos_bin.tolist(),
        "frames_by_bin": frames_bin.tolist(),
        "oracle": {},
    }
    for k in ORACLE_K:
        tpk = tp + oracle_tp_add[k]
        out["oracle"][str(k)] = {
            "frame_micro_f1": f1(tpk.sum(), oracle_fp[k].sum(), oracle_fn[k].sum()),
            "frame_macro_f1": float(
                np.mean([f1(tpk[c], oracle_fp[k][c], oracle_fn[k][c]) for c in range(C)])
            ),
            "per_class_f1": [f1(tpk[c], oracle_fp[k][c], oracle_fn[k][c]) for c in range(C)],
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default=None, help="default: best_e_* in the run dir")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--frame-th", type=float, default=None, help="default: config EVAL_FRAME_THRESHOLD")
    ap.add_argument("--out-dir", default=str(ROOT / "experiments" / "analysis" / "boundary_errors"))
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    ckpt = Path(args.checkpoint).resolve() if args.checkpoint else Path(find_best_checkpoint(str(run_dir)))
    preds, tars, pon, ton = predict(run_dir, ckpt, args.split)
    th = args.frame_th if args.frame_th is not None else float(config_mod.EVAL_FRAME_THRESHOLD)
    res = analyze(preds, tars, th)

    # Cross-check against the project's frame metric.
    ref = evaluate_ipt_chunks(preds, tars, pon, ton, onset_th=config_mod.EVAL_ONSET_THRESHOLD, frame_th=th)
    res["check_project_frame_micro_f1"] = float(ref["frame"]["micro_f1"])
    res["check_project_frame_macro_f1"] = float(ref["frame"]["macro_f1"])
    res.update({"run": str(run_dir), "checkpoint": str(ckpt), "split": args.split, "n_chunks": len(preds)})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = run_dir.relative_to(ROOT / "runs").as_posix().replace("/", "__") if (ROOT / "runs") in run_dir.parents else run_dir.name
    out = out_dir / f"{name}__{ckpt.name}__{args.split}.json"
    out.write_text(json.dumps(res, indent=2))

    fp_all = np.array(res["fp_by_bin"]).sum(0)
    fn_all = np.array(res["fn_by_bin"]).sum(0)
    err = fp_all + fn_all
    print(f"{name}  {ckpt.name}  split={args.split}  chunks={len(preds)}  th={th}")
    print(f"frame MI {res['frame_micro_f1']*100:.2f} (project {res['check_project_frame_micro_f1']*100:.2f})  "
          f"MA {res['frame_macro_f1']*100:.2f} (project {res['check_project_frame_macro_f1']*100:.2f})")
    print("dist bin   FP      FN      share of errors   cum")
    cum = 0
    for b, a, n, e in zip(res["bins"], fp_all, fn_all, err):
        cum += e
        print(f"{b:>7s} {a:7d} {n:7d}   {e / err.sum() * 100:6.1f}%        {cum / err.sum() * 100:6.1f}%")
    print("oracle (fix all errors within <=k frames of a boundary):")
    for k, v in res["oracle"].items():
        print(f"  k={k:>2s}: frame MI {v['frame_micro_f1']*100:.2f}  MA {v['frame_macro_f1']*100:.2f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
