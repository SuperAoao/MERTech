#!/usr/bin/env python3
"""Same-ckpt ablation: tremolo onset suppress × threshold sweep.

Loads predictions once, then evaluates a grid of TSOS settings. Each setting
runs default thresholds + per-class threshold sweep.

Example:
  python scripts/ablate_tsos_threshold.py \\
    --run runs/guzheng/2026-07-22_fpt_tremolo_test_select \\
    --output-dir runs/guzheng/2026-07-22_fpt_tremolo_test_select/test_tremolo_on_align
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
from load_data import load  # noqa: E402
from metrics_ipt import (  # noqa: E402
    IPT_NAMES,
    TREMOLO_IDX,
    bundle_to_json_serializable,
    run_full_validation_metrics,
)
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
        help="Default: <run>/test_tremolo_on_align",
    )
    return p.parse_args()


def _pct(x: float) -> str:
    return f"{100.0 * float(x):5.1f}%"


def _summarize(bundle: dict, setting: dict) -> dict:
    ipt_def = bundle["ipt_default_thresholds"]
    ipt_sw = bundle.get("ipt_swept_thresholds") or ipt_def
    sweep = bundle.get("threshold_sweep") or {}
    trem = TREMOLO_IDX
    trem_name = IPT_NAMES[trem]
    per = (sweep.get("per_class") or {}).get(trem_name, {})
    prepost = bundle.get("prepost") or {}
    after = prepost.get("after") or {}
    return {
        **setting,
        "frame_mi_default": float(ipt_def["frame"]["micro_f1"]),
        "event_mi_default": float(ipt_def["event"]["micro_f1"]),
        "tremolo_frame_default": float(ipt_def["frame"]["per_class_f1"][trem]),
        "tremolo_event_default": float(ipt_def["event"]["per_class_f1"][trem]),
        "frame_mi_swept": float(ipt_sw["frame"]["micro_f1"]),
        "event_mi_swept": float(ipt_sw["event"]["micro_f1"]),
        "tremolo_frame_swept": float(ipt_sw["frame"]["per_class_f1"][trem]),
        "tremolo_event_swept": float(ipt_sw["event"]["per_class_f1"][trem]),
        "tremolo_best_onset_th": per.get("best_onset_th"),
        "tremolo_best_frame_th": per.get("best_frame_th"),
        "note_f1_after": float(after.get("note_f1", float("nan"))),
        "tremolo_note_f1_after": float(
            (prepost.get("per_class_note_f1_after") or [float("nan")] * 7)[trem]
        ),
    }


def build_settings() -> list[dict]:
    """TSOS × pitch_th × align grid (same ckpt)."""
    settings: list[dict] = []
    settings.append(
        {
            "id": "off",
            "enabled": False,
            "pitch_th": 0.5,
            "align_lookback": 0,
        }
    )
    # Legacy TSOS (no align), pitch-threshold sweep
    for pitch_th in (0.3, 0.4, 0.5, 0.6):
        settings.append(
            {
                "id": f"on_align0_pitch{pitch_th}",
                "enabled": True,
                "pitch_th": float(pitch_th),
                "align_lookback": 0,
            }
        )
    # Align lookback sweep at default pitch_th=0.5
    for align in (1, 3, 5, 7, 10):
        settings.append(
            {
                "id": f"on_align{align}_pitch0.5",
                "enabled": True,
                "pitch_th": 0.5,
                "align_lookback": int(align),
            }
        )
    # Pitch-threshold sweep with align=5 (paper setting)
    for pitch_th in (0.3, 0.4, 0.6):
        settings.append(
            {
                "id": f"on_align5_pitch{pitch_th}",
                "enabled": True,
                "pitch_th": float(pitch_th),
                "align_lookback": 5,
            }
        )
    return settings


def format_table(rows: list[dict]) -> str:
    headers = [
        "id",
        "en",
        "pitch",
        "align",
        "trem_F_def",
        "trem_E_def",
        "trem_E_sw",
        "o_th",
        "f_th",
        "evt_MI_def",
        "evt_MI_sw",
        "note_F1",
        "trem_note",
    ]
    lines = ["\t".join(headers)]
    for r in rows:
        lines.append(
            "\t".join(
                [
                    str(r["id"]),
                    "Y" if r["enabled"] else "N",
                    f"{r['pitch_th']:.1f}",
                    str(r["align_lookback"]),
                    _pct(r["tremolo_frame_default"]),
                    _pct(r["tremolo_event_default"]),
                    _pct(r["tremolo_event_swept"]),
                    str(r["tremolo_best_onset_th"]),
                    str(r["tremolo_best_frame_th"]),
                    _pct(r["event_mi_default"]),
                    _pct(r["event_mi_swept"]),
                    _pct(r["note_f1_after"]),
                    _pct(r["tremolo_note_f1_after"]),
                ]
            )
        )
    return "\n".join(lines) + "\n"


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
        raise FileNotFoundError(f"Checkpoint not found for run: {run_dir}")
    ckpt = Path(ckpt).resolve()

    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else run_dir / "test_tremolo_on_align"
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
    print("inferring...", flush=True)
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
    print(f"n_chunks={len(pred_ipt_chunks)}", flush=True)

    settings = build_settings()
    rows = []
    details = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for s in settings:
        print(
            f"\n=== {s['id']}  enabled={s['enabled']} "
            f"pitch_th={s['pitch_th']} align={s['align_lookback']} ===",
            flush=True,
        )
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
            tremolo_onset_suppress=bool(s["enabled"]),
            tremolo_onset_suppress_pitch_th=float(s["pitch_th"]),
            tremolo_onset_suppress_align_lookback=int(s["align_lookback"]),
        )
        row = _summarize(bundle, s)
        rows.append(row)
        details.append(
            {
                "setting": s,
                "summary": row,
                "metrics": bundle_to_json_serializable(bundle),
            }
        )
        print(
            f"  tremolo event def/swept: "
            f"{_pct(row['tremolo_event_default'])} / {_pct(row['tremolo_event_swept'])}"
            f"  (best o/f={row['tremolo_best_onset_th']}/{row['tremolo_best_frame_th']})",
            flush=True,
        )

    table = format_table(rows)
    payload = {
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt),
        "test_group": test_groups,
        "timestamp": stamp,
        "threshold_sweep_grid": list(config_mod.THRESHOLD_SWEEP_VALUES),
        "rows": rows,
        "details": details,
    }

    txt_path = out_dir / f"ablation_tsos_threshold_{stamp}.txt"
    json_path = out_dir / f"ablation_tsos_threshold_{stamp}.json"
    md_path = out_dir / "ABLATION_SUMMARY.md"
    latest_json = out_dir / "latest.json"

    header = (
        f"run       : {run_dir}\n"
        f"checkpoint: {ckpt}\n"
        f"test_group: {','.join(test_groups)}\n"
        f"timestamp : {stamp}\n"
        f"grid      : threshold_sweep={config_mod.THRESHOLD_SWEEP_VALUES}\n"
        f"{'=' * 72}\n"
        "Columns: trem_*_def = default th=0.5; trem_E_sw = after per-class sweep;\n"
        "o_th/f_th = tremolo best thresholds from sweep.\n"
        f"{'=' * 72}\n"
    )
    with txt_path.open("w", encoding="utf-8") as f:
        f.write(header)
        f.write(table)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with latest_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Markdown summary sorted by tremolo event (swept)
    ranked = sorted(rows, key=lambda r: r["tremolo_event_swept"], reverse=True)
    md = [
        "# TSOS × threshold-sweep ablation",
        "",
        f"- Run: `{run_dir.name}`",
        f"- Checkpoint: `{ckpt.name}`",
        f"- Timestamp: `{stamp}`",
        "",
        "| id | TSOS | pitch_th | align | trem frame@0.5 | trem event@0.5 | trem event@sweep | best o/f | event MI@0.5 | event MI@sweep |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in ranked:
        md.append(
            "| `{id}` | {en} | {p:.1f} | {a} | {tf} | {te} | {tes} | {o}/{f} | {emi} | {emis} |".format(
                id=r["id"],
                en="ON" if r["enabled"] else "OFF",
                p=r["pitch_th"],
                a=r["align_lookback"],
                tf=_pct(r["tremolo_frame_default"]).strip(),
                te=_pct(r["tremolo_event_default"]).strip(),
                tes=_pct(r["tremolo_event_swept"]).strip(),
                o=r["tremolo_best_onset_th"],
                f=r["tremolo_best_frame_th"],
                emi=_pct(r["event_mi_default"]).strip(),
                emis=_pct(r["event_mi_swept"]).strip(),
            )
        )
    md.append("")
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("\n" + header + table, flush=True)
    print(f"Saved: {txt_path}", flush=True)
    print(f"Saved: {json_path}", flush=True)
    print(f"Saved: {md_path}", flush=True)


if __name__ == "__main__":
    main()
