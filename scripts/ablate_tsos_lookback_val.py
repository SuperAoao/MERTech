#!/usr/bin/env python3
"""Validation-only TSOS align lookback ablation (decode-only, no retrain).

Sweeps L ∈ {0, 1, 3, 5, 7, 10} at pitch_th=0.5 on the validation split.
Selection metric: tremolo event F1 at default thresholds 0.5 (TSOS-on).

Example:
  python scripts/ablate_tsos_lookback_val.py \\
    --run runs/guzheng/2026-07-22_fpt_tremolo_test_select \\
    --checkpoint runs/guzheng/2026-07-22_fpt_tremolo_test_select/best_e_1050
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
    evaluate_ipt_chunks,
)
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

LOOKBACKS = (0, 1, 3, 5, 7, 10)
PITCH_TH = 0.5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=str, required=True)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--split", type=str, default="validation")
    p.add_argument("--model-name", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=None)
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
        raise FileNotFoundError(f"Checkpoint not found for {run_dir}")
    ckpt = Path(ckpt).resolve()

    model_name = args.model_name or str(cfg.get("experiment_id", run_dir.name))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    split = "validation" if args.split in ("val", "validation") else args.split

    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else run_dir / "val_tsos_lookback_ablation"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = config_mod.dataset_dir()
    if not os.path.isabs(dataset_root):
        dataset_root = str(ROOT / dataset_root)
    wav_dir = os.path.join(dataset_root, "data")
    csv_dir = os.path.join(dataset_root, "labels")
    print(f"loading split={split}", flush=True)
    X, Y, _, Yo, _, _ = load(wav_dir, csv_dir, [split], None, None)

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
    pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch = [], [], [], [], []
    print("inferring...", flush=True)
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
            t_len = int(Y[i].shape[-1])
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
    print(f"n_chunks={len(pred_ipt)}", flush=True)
    del model
    torch.cuda.empty_cache()

    rows = []
    # Off baseline
    settings = [{"id": "off", "enabled": False, "align": 0}]
    for L in LOOKBACKS:
        settings.append({"id": f"on_L{L}", "enabled": True, "align": int(L)})

    for s in settings:
        print(
            f"=== {s['id']} enabled={s['enabled']} align={s['align']} ===",
            flush=True,
        )
        m = evaluate_ipt_chunks(
            pred_ipt,
            tar_ipt,
            pred_on,
            tar_on,
            onset_th=0.5,
            frame_th=0.5,
            pred_pitch_chunks=pred_pitch,
            tremolo_onset_suppress=bool(s["enabled"]),
            tremolo_onset_suppress_pitch_th=PITCH_TH,
            tremolo_onset_suppress_align_lookback=int(s["align"]),
        )
        trem_e = float(m["event"]["per_class_f1"][TREMOLO_IDX])
        trem_f = float(m["frame"]["per_class_f1"][TREMOLO_IDX])
        row = {
            "id": s["id"],
            "enabled": bool(s["enabled"]),
            "align_lookback": int(s["align"]),
            "pitch_th": PITCH_TH,
            "tremolo_frame_f1": trem_f,
            "tremolo_event_f1": trem_e,
            "event_ma": float(m["event"]["macro_f1"]),
            "event_mi": float(m["event"]["micro_f1"]),
            "frame_ma": float(m["frame"]["macro_f1"]),
            "frame_mi": float(m["frame"]["micro_f1"]),
            "per_class_event_f1": {
                IPT_NAMES[c]: float(m["event"]["per_class_f1"][c])
                for c in range(len(IPT_NAMES))
            },
        }
        rows.append(row)
        print(
            f"  tremolo event={100*trem_e:.1f}  frame={100*trem_f:.1f}  "
            f"event MA={100*row['event_ma']:.1f}",
            flush=True,
        )

    # Rank enabled lookbacks by tremolo event F1 (selection metric)
    enabled = [r for r in rows if r["enabled"]]
    ranked = sorted(enabled, key=lambda r: r["tremolo_event_f1"], reverse=True)
    best = ranked[0]
    # Ties: prefer L=5 if equal, else smallest L among max
    top_score = best["tremolo_event_f1"]
    tied = [r for r in enabled if abs(r["tremolo_event_f1"] - top_score) < 1e-12]
    if any(r["align_lookback"] == 5 for r in tied):
        selected = next(r for r in tied if r["align_lookback"] == 5)
        tie_note = "L=5 among tied maxima"
    else:
        selected = min(tied, key=lambda r: r["align_lookback"])
        tie_note = f"smallest L among tied maxima (L={selected['align_lookback']})"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {
        "model_name": model_name,
        "seed": seed,
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt),
        "split": split,
        "n_chunks": len(pred_ipt),
        "selection_metric": "tremolo_event_f1 @ th=0.5, TSOS on, pitch_th=0.5",
        "lookbacks": list(LOOKBACKS),
        "timestamp": stamp,
        "rows": rows,
        "ranked_enabled": ranked,
        "selected": {
            "align_lookback": selected["align_lookback"],
            "tremolo_event_f1": selected["tremolo_event_f1"],
            "event_ma": selected["event_ma"],
            "tie_note": tie_note,
            "paper_L5_ok": selected["align_lookback"] == 5
            or any(
                r["align_lookback"] == 5 and abs(r["tremolo_event_f1"] - top_score) < 1e-12
                for r in enabled
            ),
        },
    }

    json_path = out_dir / f"lookback_val_{stamp}.json"
    latest = out_dir / "latest.json"
    md_path = out_dir / "LOOKBACK_VAL_SUMMARY.md"
    json_path.write_text(json.dumps(payload, indent=2))
    latest.write_text(json.dumps(payload, indent=2))

    md = [
        f"# Val lookback ablation — {model_name} seed {seed}",
        "",
        f"- checkpoint: `{ckpt}`",
        f"- split: **{split}** (n_chunks={len(pred_ipt)})",
        f"- selection: tremolo event F1, th=0.5, TSOS on, pitch_th=0.5",
        f"- selected L: **{selected['align_lookback']}** ({tie_note})",
        f"- paper L=5 acceptable: **{payload['selected']['paper_L5_ok']}**",
        "",
        "| L | tremolo event | tremolo frame | event MA | event MI |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        L = "off" if not r["enabled"] else str(r["align_lookback"])
        md.append(
            f"| {L} | {100*r['tremolo_event_f1']:.1f} | {100*r['tremolo_frame_f1']:.1f} "
            f"| {100*r['event_ma']:.1f} | {100*r['event_mi']:.1f} |"
        )
    md.append("")
    md_path.write_text("\n".join(md) + "\n")
    print("wrote", json_path, flush=True)
    print("wrote", md_path, flush=True)
    print(
        f"SELECTED L={selected['align_lookback']} "
        f"tremolo_event={100*selected['tremolo_event_f1']:.1f} "
        f"paper_L5_ok={payload['selected']['paper_L5_ok']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
