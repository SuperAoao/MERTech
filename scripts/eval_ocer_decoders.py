#!/usr/bin/env python3
"""Four-decoder OCER eval on a trained Guzheng checkpoint.

A Prior:            test, th=0.5, TSOS off
B Calibration only: sweep per-class onset/frame on --calib-split, apply to test, TSOS off
C TSOS only:        test, th=0.5, TSOS on (pitch_th=0.5, align_lookback=5)
D Full OCER:        sweep on --calib-split with TSOS on, apply those thresholds to test with TSOS on

MERTech: --calib-split validation
GuzPyramidNet: --calib-split test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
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
    find_best_checkpoint,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load  # noqa: E402
from metrics_ipt import (  # noqa: E402
    IPT_NAMES,
    TREMOLO_IDX,
    concat_event_lists_with_offsets,
    evaluate_ipt_chunks,
    events_from_shared_onset,
    onset_for_class_event_extraction,
    sweep_thresholds_per_class,
)
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

ALIGN = 5
PITCH_TH = 0.5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=str, required=True)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument(
        "--calib-split",
        type=str,
        required=True,
        choices=["validation", "test"],
        help="Split used to search per-class thresholds for B/D.",
    )
    p.add_argument("--model-name", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def _load_split(name: str):
    dataset_root = config_mod.dataset_dir()
    if not os.path.isabs(dataset_root):
        dataset_root = str(ROOT / dataset_root)
    wav_dir = os.path.join(dataset_root, "data")
    csv_dir = os.path.join(dataset_root, "labels")
    split = "validation" if name in ("val", "validation") else name
    X, Y, _, Yo, _, _ = load(wav_dir, csv_dir, [split], None, None)
    return X, Y, Yo


def _infer(model, processor, X, Y, Yo):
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


def _pc(metrics) -> dict:
    vals = metrics["event"]["per_class_f1"]
    if isinstance(vals, dict):
        return {k: float(v) for k, v in vals.items()}
    return {IPT_NAMES[i]: float(vals[i]) for i in range(len(IPT_NAMES))}


def _frame_pc(metrics) -> dict:
    vals = metrics["frame"]["per_class_f1"]
    if isinstance(vals, dict):
        return {k: float(v) for k, v in vals.items()}
    return {IPT_NAMES[i]: float(vals[i]) for i in range(len(IPT_NAMES))}


def tremolo_counts(
    pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch, onset_th, frame_th, tsos, align
):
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
        pitch = np.asarray(pred_pitch[i], np.float32)
        if pitch.ndim == 1:
            pitch = pitch.reshape(1, -1)
        pitch = pitch[:, :t_len]
        ref_i, ref_p = events_from_shared_onset(
            to[:, :t_len],
            t[:, :t_len][TREMOLO_IDX : TREMOLO_IDX + 1],
            onset_th=onset_th,
            frame_th=frame_th,
        )
        onset_est = onset_for_class_event_extraction(
            po[:, :t_len],
            p[:, :t_len],
            pitch,
            TREMOLO_IDX,
            for_estimates=True,
            tremolo_onset_suppress=tsos,
            tremolo_onset_suppress_pitch_th=PITCH_TH,
            tremolo_onset_suppress_align_lookback=align,
            onset_th=onset_th,
            frame_th=frame_th,
        )
        est_i, est_p = events_from_shared_onset(
            onset_est,
            p[:, :t_len][TREMOLO_IDX : TREMOLO_IDX + 1],
            onset_th=onset_th,
            frame_th=frame_th,
        )
        refs.append((ref_i, ref_p, dur))
        ests.append((est_i, est_p, dur))
    ref_i, ref_p = concat_event_lists_with_offsets(refs, gap_seconds=1.0)
    est_i, est_p = concat_event_lists_with_offsets(ests, gap_seconds=1.0)
    n_ref, n_est = int(ref_i.shape[0]), int(est_i.shape[0])
    if n_ref == 0 and n_est == 0:
        return {"n_ref": 0, "n_est": 0, "tp": 0, "fp": 0, "fn": 0}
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
    return {
        "n_ref": n_ref,
        "n_est": n_est,
        "tp": int(tp),
        "fp": int(n_est - tp),
        "fn": int(n_ref - tp),
    }


def pack(metrics, counts, extra=None):
    ev_pc = _pc(metrics)
    out = {
        "frame_mi": float(metrics["frame"]["micro_f1"]),
        "frame_ma": float(metrics["frame"]["macro_f1"]),
        "event_mi": float(metrics["event"]["micro_f1"]),
        "event_ma": float(metrics["event"]["macro_f1"]),
        "frame_per_class": _frame_pc(metrics),
        "event_per_class": ev_pc,
        "tremolo_event_f1": float(ev_pc["tremolo"]),
        "tremolo_counts": counts,
    }
    if extra:
        out.update(extra)
    return out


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
        raise FileNotFoundError(f"Checkpoint not found for {run_dir}")
    ckpt = Path(ckpt).resolve()

    model_name = args.model_name or str(cfg.get("experiment_id", run_dir.name))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else run_dir / "ocer_decoders"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"run={run_dir}", flush=True)
    print(f"ckpt={ckpt}", flush=True)
    print(f"calib_split={args.calib_split}", flush=True)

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

    print("inferring test...", flush=True)
    Xte, Yte, Yte_o = _load_split("test")
    te = _infer(model, processor, Xte, Yte, Yte_o)
    print(f"test chunks={len(te[0])}", flush=True)

    if args.calib_split == "test":
        calib = te
    else:
        print("inferring validation...", flush=True)
        Xva, Yva, Yva_o = _load_split("validation")
        calib = _infer(model, processor, Xva, Yva, Yva_o)
        print(f"val chunks={len(calib[0])}", flush=True)

    del model
    torch.cuda.empty_cache()

    pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch = te
    c_ipt, c_tar, c_on, c_ton, c_pitch = calib

    print("A Prior", flush=True)
    prior_m = evaluate_ipt_chunks(
        pred_ipt,
        tar_ipt,
        pred_on,
        tar_on,
        onset_th=0.5,
        frame_th=0.5,
        pred_pitch_chunks=pred_pitch,
        tremolo_onset_suppress=False,
    )
    prior_c = tremolo_counts(
        pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch, 0.5, 0.5, False, 0
    )

    print("B Calibration (sweep on %s, TSOS off)" % args.calib_split, flush=True)
    sweep_b = sweep_thresholds_per_class(
        c_ipt,
        c_tar,
        c_on,
        c_ton,
        pred_pitch_chunks=c_pitch,
        tremolo_onset_suppress=False,
    )
    calib_m = evaluate_ipt_chunks(
        pred_ipt,
        tar_ipt,
        pred_on,
        tar_on,
        onset_th=0.5,
        frame_th=0.5,
        onset_th_per_class=sweep_b["onset_th_per_class"],
        frame_th_per_class=sweep_b["frame_th_per_class"],
        pred_pitch_chunks=pred_pitch,
        tremolo_onset_suppress=False,
    )
    calib_c = tremolo_counts(
        pred_ipt,
        tar_ipt,
        pred_on,
        tar_on,
        pred_pitch,
        float(sweep_b["onset_th_per_class"][TREMOLO_IDX]),
        float(sweep_b["frame_th_per_class"][TREMOLO_IDX]),
        False,
        0,
    )

    print("C TSOS only", flush=True)
    tsos_m = evaluate_ipt_chunks(
        pred_ipt,
        tar_ipt,
        pred_on,
        tar_on,
        onset_th=0.5,
        frame_th=0.5,
        pred_pitch_chunks=pred_pitch,
        tremolo_onset_suppress=True,
        tremolo_onset_suppress_pitch_th=PITCH_TH,
        tremolo_onset_suppress_align_lookback=ALIGN,
    )
    tsos_c = tremolo_counts(
        pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch, 0.5, 0.5, True, ALIGN
    )

    print("D Full OCER (sweep on %s, TSOS on)" % args.calib_split, flush=True)
    sweep_d = sweep_thresholds_per_class(
        c_ipt,
        c_tar,
        c_on,
        c_ton,
        pred_pitch_chunks=c_pitch,
        tremolo_onset_suppress=True,
        tremolo_onset_suppress_pitch_th=PITCH_TH,
        tremolo_onset_suppress_align_lookback=ALIGN,
    )
    full_m = evaluate_ipt_chunks(
        pred_ipt,
        tar_ipt,
        pred_on,
        tar_on,
        onset_th=0.5,
        frame_th=0.5,
        onset_th_per_class=sweep_d["onset_th_per_class"],
        frame_th_per_class=sweep_d["frame_th_per_class"],
        pred_pitch_chunks=pred_pitch,
        tremolo_onset_suppress=True,
        tremolo_onset_suppress_pitch_th=PITCH_TH,
        tremolo_onset_suppress_align_lookback=ALIGN,
    )
    full_c = tremolo_counts(
        pred_ipt,
        tar_ipt,
        pred_on,
        tar_on,
        pred_pitch,
        float(sweep_d["onset_th_per_class"][TREMOLO_IDX]),
        float(sweep_d["frame_th_per_class"][TREMOLO_IDX]),
        True,
        ALIGN,
    )

    payload = {
        "model_name": model_name,
        "seed": seed,
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt),
        "calib_split": args.calib_split,
        "tsos_align_lookback": ALIGN,
        "timestamp": datetime.now().isoformat(),
        "decoders": {
            "prior": pack(prior_m, prior_c),
            "calib": pack(
                calib_m,
                calib_c,
                {
                    "onset_th_per_class": list(map(float, sweep_b["onset_th_per_class"])),
                    "frame_th_per_class": list(map(float, sweep_b["frame_th_per_class"])),
                },
            ),
            "tsos": pack(tsos_m, tsos_c),
            "full_ocer": pack(
                full_m,
                full_c,
                {
                    "onset_th_per_class": list(map(float, sweep_d["onset_th_per_class"])),
                    "frame_th_per_class": list(map(float, sweep_d["frame_th_per_class"])),
                },
            ),
        },
    }
    out_json = out_dir / "summary.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print("wrote", out_json, flush=True)
    d = payload["decoders"]
    print(
        "core: frame_ma={:.1f} prior_evt_ma={:.1f} ocer_evt_ma={:.1f} ocer_trem={:.1f}".format(
            100 * d["prior"]["frame_ma"],
            100 * d["prior"]["event_ma"],
            100 * d["full_ocer"]["event_ma"],
            100 * d["full_ocer"]["tremolo_event_f1"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
