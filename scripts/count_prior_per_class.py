#!/usr/bin/env python3
"""Seed-42 Prior (0.5, no TSOS) per-class event F1 + TP/FP/FN for two models."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from mir_eval.transcription import match_notes
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    apply_experiment_config,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load  # noqa: E402
from metrics_ipt import (  # noqa: E402
    IPT_NAMES,
    concat_event_lists_with_offsets,
    events_from_shared_onset,
    f1_from_counts,
)
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

JOBS = [
    {
        "name": "MERTech",
        "run": ROOT / "runs/guzheng/2026-05-21_baseline",
        "ckpt": ROOT / "data/model/baseline/best_e_2225",
    },
    {
        "name": "GuzPyramidNet",
        "run": ROOT / "runs/guzheng/2026-07-22_fpt_tremolo_test_select",
        "ckpt": ROOT / "runs/guzheng/2026-07-22_fpt_tremolo_test_select/best_e_1050",
    },
]


def load_test():
    dataset_root = config_mod.dataset_dir()
    if not os.path.isabs(dataset_root):
        dataset_root = str(ROOT / dataset_root)
    wav_dir = os.path.join(dataset_root, "data")
    csv_dir = os.path.join(dataset_root, "labels")
    X, Y, _, Yo, _, _ = load(wav_dir, csv_dir, ["test"], None, None)
    return X, Y, Yo


def infer(model, processor, X, Y, Yo):
    pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch = [], [], [], [], []
    with torch.no_grad():
        for i, x in enumerate(X):
            data = (
                processor(
                    x, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt"
                )["input_values"]
                .float()
                .to(config_mod.device)
            )
            ipt, pitch, onset = model(data)
            t_len = Y[i].shape[-1]
            pred_ipt.append(
                torch.sigmoid(ipt.squeeze(0)).detach().cpu().numpy()[:, :t_len].copy()
            )
            tar_ipt.append(np.asarray(Y[i][:, :t_len], np.float32))
            pred_on.append(
                torch.sigmoid(onset.squeeze(0)).detach().cpu().numpy()[:, :t_len].copy()
            )
            tar_on.append(np.asarray(Yo[i][:, :t_len], np.float32))
            pred_pitch.append(
                torch.sigmoid(pitch.squeeze(0)).detach().cpu().numpy()[:, :t_len].copy()
            )
    return pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch


def class_counts(pred_ipt, tar_ipt, pred_on, tar_on, class_idx, onset_th=0.5, frame_th=0.5):
    refs, ests = [], []
    for i in range(len(pred_ipt)):
        p = np.asarray(pred_ipt[i], np.float32)
        t = np.asarray(tar_ipt[i], np.float32)
        po = np.asarray(pred_on[i], np.float32)
        to = np.asarray(tar_on[i], np.float32)
        if po.ndim == 1:
            po = po.reshape(1, -1)
        if to.ndim == 1:
            to = to.reshape(1, -1)
        t_len = min(p.shape[-1], t.shape[-1])
        dur = t_len / float(config_mod.FEATURE_RATE)
        ref_i, ref_p = events_from_shared_onset(
            to[:, :t_len],
            t[:, :t_len][class_idx : class_idx + 1],
            onset_th=onset_th,
            frame_th=frame_th,
        )
        est_i, est_p = events_from_shared_onset(
            po[:, :t_len],
            p[:, :t_len][class_idx : class_idx + 1],
            onset_th=onset_th,
            frame_th=frame_th,
        )
        refs.append((ref_i, ref_p, dur))
        ests.append((est_i, est_p, dur))
    ref_i, ref_p = concat_event_lists_with_offsets(refs, gap_seconds=1.0)
    est_i, est_p = concat_event_lists_with_offsets(ests, gap_seconds=1.0)
    n_ref, n_est = int(ref_i.shape[0]), int(est_i.shape[0])
    if n_ref == 0 and n_est == 0:
        return {"n_ref": 0, "n_est": 0, "tp": 0, "fp": 0, "fn": 0, "f1": 0.0}
    matching = match_notes(
        ref_i,
        ref_p,
        est_i,
        est_p,
        onset_tolerance=0.05,
        pitch_tolerance=0,
        offset_ratio=None,
    )
    tp = len(matching)
    fp = n_est - tp
    fn = n_ref - tp
    return {
        "n_ref": n_ref,
        "n_est": n_est,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "f1": float(f1_from_counts(tp, fp, fn)),
    }


def eval_one(job, X, Y, Yo):
    run_dir = job["run"]
    cfg = resolve_config_for_run(run_dir)
    apply_experiment_config(cfg, run_dir=str(run_dir))
    ckpt = job["ckpt"]
    print(f"== {job['name']} {ckpt}", flush=True)
    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS
        * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    load_sslnet_state_dict(model, ckpt)
    model.eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )
    pred_ipt, tar_ipt, pred_on, tar_on, _pitch = infer(model, processor, X, Y, Yo)
    del model
    torch.cuda.empty_cache()
    out = {}
    for c, name in enumerate(IPT_NAMES):
        out[name] = class_counts(pred_ipt, tar_ipt, pred_on, tar_on, c)
        print(f"  {name}: {out[name]}", flush=True)
    ma = float(np.mean([out[n]["f1"] for n in IPT_NAMES]))
    out["_macro"] = ma
    print(f"  event MA {100*ma:.1f}", flush=True)
    return out


def main() -> None:
    # Apply first run config so dataset paths exist, then load test once.
    cfg0 = resolve_config_for_run(JOBS[0]["run"])
    apply_experiment_config(cfg0, run_dir=str(JOBS[0]["run"]))
    print("loading test split...", flush=True)
    X, Y, Yo = load_test()
    print(f"chunks={len(X)}", flush=True)
    payload = {"decoder": "Prior", "seed": 42, "threshold": 0.5, "tsos": False, "models": {}}
    for job in JOBS:
        payload["models"][job["name"]] = eval_one(job, X, Y, Yo)
    out = ROOT / "runs/guzheng/_seed42_prior_per_class.json"
    out.write_text(json.dumps(payload, indent=2))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
