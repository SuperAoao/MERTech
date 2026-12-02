#!/usr/bin/env python3
"""Run failure-mode inspection on the test split for a finished run.

Saves plots under <run>/failure_inspection_test/ for chunks with high frame F1
but low event F1 (same criteria as training-time failure_inspection).

Example:
  python scripts/failure_inspect_test.py --run runs/guzheng/2026-05-21_baseline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    apply_experiment_config,
    find_best_checkpoint,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from failure_inspection import record_failure_modes  # noqa: E402
from load_data import load  # noqa: E402
from metrics_ipt import IPT_NAMES, run_full_validation_metrics  # noqa: E402
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=str, required=True)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--test-group", type=str, default="test")
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Default: <run>/failure_inspection_test",
    )
    p.add_argument(
        "--max-plots-per-class",
        type=int,
        default=None,
        help="Override FAILURE_MAX_PLOTS_PER_CLASS",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run).resolve()
    cfg = resolve_config_for_run(run_dir)
    apply_experiment_config(cfg, run_dir=str(run_dir))

    ckpt = (
        Path(args.checkpoint).resolve()
        if args.checkpoint
        else find_best_checkpoint(run_dir)
    )
    if ckpt is None or not Path(ckpt).exists():
        raise FileNotFoundError(f"Checkpoint not found under {run_dir}")
    ckpt = Path(ckpt).resolve()

    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else run_dir / "failure_inspection_test"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    test_groups = [g.strip() for g in args.test_group.split(",") if g.strip()]
    dataset_root = config_mod.dataset_dir()
    if not os.path.isabs(dataset_root):
        dataset_root = str(ROOT / dataset_root)
    wav_dir = os.path.join(dataset_root, "data")
    csv_dir = os.path.join(dataset_root, "labels")
    Xte, Yte, _, Yte_o, _, _ = load(wav_dir, csv_dir, test_groups, None, None)

    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS
        * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    load_sslnet_state_dict(model, ckpt)
    model.eval()
    print(f"loaded {ckpt}", flush=True)

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )
    pred_ipt_chunks, tar_ipt_chunks = [], []
    pred_onset_chunks, tar_onset_chunks = [], []
    pred_pitch_chunks = []
    print(f"inferring n={len(Xte)} ...", flush=True)
    with torch.no_grad():
        for i, x in enumerate(Xte):
            data = (
                processor(
                    x, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt"
                )["input_values"]
                .float()
                .to(config_mod.device)
            )
            ipt, pitch, onset = model(data)
            f_pred = torch.sigmoid(ipt.squeeze(0)).detach().cpu().numpy()
            p_pred = torch.sigmoid(pitch.squeeze(0)).detach().cpu().numpy()
            o_pred = torch.sigmoid(onset.squeeze(0)).detach().cpu().numpy()
            t_len = Yte[i].shape[-1]
            pred_ipt_chunks.append(f_pred[:, :t_len].copy())
            tar_ipt_chunks.append(np.asarray(Yte[i][:, :t_len], dtype=np.float32))
            pred_onset_chunks.append(o_pred[:, :t_len].copy())
            tar_onset_chunks.append(np.asarray(Yte_o[i][:, :t_len], dtype=np.float32))
            pred_pitch_chunks.append(p_pred[:, :t_len].copy())

    print("computing metrics + failure plots...", flush=True)
    bundle = run_full_validation_metrics(
        pred_ipt_chunks,
        tar_ipt_chunks,
        pred_onset_chunks,
        tar_onset_chunks,
        do_threshold_sweep=True,
        onset_tolerance=config_mod.EVAL_ONSET_TOLERANCE,
        event_gap_seconds=config_mod.EVAL_EVENT_GAP_SECONDS,
        default_onset_th=config_mod.EVAL_ONSET_THRESHOLD,
        default_frame_th=config_mod.EVAL_FRAME_THRESHOLD,
        sweep_focus_classes=config_mod.THRESHOLD_SWEEP_FOCUS_CLASSES,
        pred_pitch_chunks=pred_pitch_chunks,
        tremolo_onset_suppress=config_mod.EVAL_TREMOLO_ONSET_SUPPRESS,
        tremolo_onset_suppress_pitch_th=config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_PITCH_THRESHOLD,
        tremolo_onset_suppress_align_lookback=config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_ALIGN_LOOKBACK,
    )

    chunk_ef1 = bundle["ipt_default_thresholds"].get("chunk_event_f1", [])
    frame_th_pc = None
    if bundle.get("threshold_sweep") is not None:
        frame_th_pc = list(bundle["threshold_sweep"]["frame_th_per_class"])

    max_plots = (
        args.max_plots_per_class
        if args.max_plots_per_class is not None
        else config_mod.FAILURE_MAX_PLOTS_PER_CLASS
    )
    # Use epoch tag 0 for test-time inspection filenames.
    saved = record_failure_modes(
        pred_ipt_chunks,
        tar_ipt_chunks,
        pred_onset_chunks,
        tar_onset_chunks,
        chunk_ef1,
        save_dir=str(out_dir),
        epoch=0,
        frame_th_per_class=frame_th_pc,
        default_frame_th=config_mod.EVAL_FRAME_THRESHOLD,
        frame_f1_min=config_mod.FAILURE_FRAME_F1_MIN,
        event_f1_max=config_mod.FAILURE_EVENT_F1_MAX,
        max_plots_per_class=max_plots,
        focus_classes=config_mod.FAILURE_FOCUS_CLASSES,
    )

    # Also dump a manifest of qualifying chunks (beyond plot cap) for browsing.
    focus = list(config_mod.FAILURE_FOCUS_CLASSES or range(config_mod.NUM_LABELS))
    candidates = []
    for c in focus:
        fth = (
            float(frame_th_pc[c])
            if frame_th_pc is not None
            else float(config_mod.EVAL_FRAME_THRESHOLD)
        )
        for i in range(len(pred_ipt_chunks)):
            from failure_inspection import _frame_f1_chunk

            ff1 = _frame_f1_chunk(pred_ipt_chunks[i][c], tar_ipt_chunks[i][c], fth)
            ef1 = float(chunk_ef1[i][c]) if chunk_ef1 else 0.0
            if ff1 < config_mod.FAILURE_FRAME_F1_MIN or ef1 > config_mod.FAILURE_EVENT_F1_MAX:
                continue
            candidates.append(
                {
                    "chunk": i,
                    "class_idx": c,
                    "class_name": IPT_NAMES[c],
                    "frame_f1": ff1,
                    "event_f1": ef1,
                    "frame_th": fth,
                }
            )
    candidates.sort(key=lambda r: (r["class_idx"], -r["frame_f1"], r["event_f1"]))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = {
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt),
        "test_group": test_groups,
        "timestamp": stamp,
        "criteria": {
            "frame_f1_min": config_mod.FAILURE_FRAME_F1_MIN,
            "event_f1_max": config_mod.FAILURE_EVENT_F1_MAX,
            "focus_classes": focus,
            "max_plots_per_class": max_plots,
            "tremolo_onset_suppress": config_mod.EVAL_TREMOLO_ONSET_SUPPRESS,
        },
        "n_chunks": len(pred_ipt_chunks),
        "n_candidates": len(candidates),
        "candidates": candidates,
        "saved_plots": saved,
        "ipt_default": {
            "frame_mi": float(bundle["ipt_default_thresholds"]["frame"]["micro_f1"]),
            "event_mi": float(bundle["ipt_default_thresholds"]["event"]["micro_f1"]),
            "per_class_frame": [
                float(x) for x in bundle["ipt_default_thresholds"]["frame"]["per_class_f1"]
            ],
            "per_class_event": [
                float(x) for x in bundle["ipt_default_thresholds"]["event"]["per_class_f1"]
            ],
        },
    }
    man_path = out_dir / f"manifest_{stamp}.json"
    with man_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with (out_dir / "latest_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved {len(saved)} plot(s) under {out_dir}", flush=True)
    print(f"Candidates (high-frame/low-event): {len(candidates)}", flush=True)
    for r in candidates[:20]:
        print(
            f"  chunk={r['chunk']:04d} {r['class_name']:10s} "
            f"frame={r['frame_f1']:.2f} event={r['event_f1']:.2f}",
            flush=True,
        )
    print(f"Manifest: {man_path}", flush=True)


if __name__ == "__main__":
    main()
