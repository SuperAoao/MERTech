#!/usr/bin/env python3
"""Export predicted (and GT) MIDI from a Guzheng IPT checkpoint on the test set.

Example:
  python scripts/export_midi.py \\
    --run runs/guzheng/2026-07-05_baseline \\
    --checkpoint runs/guzheng/2026-07-05_baseline/best_e_1665 \\
    --synthesize --max-tracks 3
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

# Conda FluidSynth needs conda libstdc++; otherwise CDLL fails with CXXABI mismatch.
_conda = os.environ.get("CONDA_PREFIX")
if _conda:
    _lib = str(Path(_conda) / "lib")
    _cur = os.environ.get("LD_LIBRARY_PATH", "")
    if _lib not in _cur.split(":"):
        os.environ["LD_LIBRARY_PATH"] = f"{_lib}:{_cur}" if _cur else _lib
        # Re-exec once so the dynamic linker picks up the new path.
        if os.environ.get("_MERTECH_FS_REEXEC") != "1":
            os.environ["_MERTECH_FS_REEXEC"] = "1"
            os.execv(sys.executable, [sys.executable, *sys.argv])

from experiment_config import (  # noqa: E402
    apply_experiment_config,
    find_best_checkpoint,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load_test_tracks  # noqa: E402
from midi_export import (  # noqa: E402
    frames_to_notes,
    merge_notes,
    synthesize_wav,
    write_midi,
)
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export MERTech predictions to MIDI")
    p.add_argument("--run", type=str, required=True, help="Run directory with config.yaml")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path (default: newest best_e_* under --run)",
    )
    p.add_argument(
        "--test-group",
        type=str,
        default="test",
        help="Split group under data/labels (default: test)",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output dir (default: <run>/midi_export)",
    )
    p.add_argument("--max-tracks", type=int, default=None, help="Limit number of tracks")
    p.add_argument(
        "--track-ids",
        type=str,
        default=None,
        help="Comma-separated track stems to export (e.g. 14,31,102)",
    )
    p.add_argument("--onset-th", type=float, default=None)
    p.add_argument("--frame-th", type=float, default=None)
    p.add_argument(
        "--synthesize",
        action="store_true",
        help="Also render WAV via FluidSynth (falls back to sine if unavailable)",
    )
    p.add_argument(
        "--sf2",
        type=str,
        default=None,
        help="SoundFont .sf2 path (e.g. a guzheng/Zheng bank). Default: TimGM6mb",
    )
    p.add_argument(
        "--program",
        type=int,
        default=107,
        help="GM program for MIDI/WAV (default 107=Koto; use 0 for many guzheng SF2s)",
    )
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    cfg = resolve_config_for_run(run_dir)
    apply_experiment_config(cfg, run_dir=str(run_dir))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    set_seed(seed)

    if args.checkpoint:
        ckpt = Path(args.checkpoint).resolve()
    else:
        ckpt = find_best_checkpoint(run_dir)
        if ckpt is None:
            raise FileNotFoundError(f"No best_e_* under {run_dir}")
        ckpt = ckpt.resolve()

    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else run_dir / "midi_export"
    )
    pred_dir = out_dir / "pred"
    gt_dir = out_dir / "gt"
    wav_dir = out_dir / "wav"
    pred_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    if args.synthesize:
        wav_dir.mkdir(parents=True, exist_ok=True)

    onset_th = (
        float(args.onset_th)
        if args.onset_th is not None
        else float(config_mod.EVAL_ONSET_THRESHOLD)
    )
    frame_th = (
        float(args.frame_th)
        if args.frame_th is not None
        else float(config_mod.EVAL_FRAME_THRESHOLD)
    )

    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS
        * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    load_sslnet_state_dict(model, ckpt)
    model.eval()
    print(f"Loaded checkpoint: {ckpt}")

    dataset_root = config_mod.dataset_dir()
    if not os.path.isabs(dataset_root):
        dataset_root = str(ROOT / dataset_root)
    wav_root = os.path.join(dataset_root, "data")
    csv_root = os.path.join(dataset_root, "labels")
    tracks = load_test_tracks(wav_root, csv_root, args.test_group)
    print(f"Loaded {len(tracks)} tracks from group={args.test_group}")

    if args.track_ids:
        want = {t.strip() for t in args.track_ids.split(",") if t.strip()}
        tracks = [tr for tr in tracks if tr["track_id"] in want]
        missing = want - {tr["track_id"] for tr in tracks}
        if missing:
            print(f"Warning: track ids not found: {sorted(missing)}")
    if args.max_tracks is not None:
        tracks = tracks[: int(args.max_tracks)]

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )

    manifest = {
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt),
        "test_group": args.test_group,
        "onset_th": onset_th,
        "frame_th": frame_th,
        "tracks": [],
    }

    print(f"Exporting {len(tracks)} track(s) → {out_dir}")
    with torch.no_grad():
        for tr in tracks:
            tid = tr["track_id"]
            pred_notes_all = []
            gt_notes_all = []
            for ci, x in enumerate(tr["X"]):
                data = (
                    processor(
                        x,
                        sampling_rate=config_mod.MERT_SAMPLE_RATE,
                        return_tensors="pt",
                    )["input_values"]
                    .float()
                    .to(config_mod.device)
                )
                _ipt, pitch_pred, onset_pred = model(data)
                p_pred = torch.sigmoid(pitch_pred.squeeze(0)).detach().cpu().numpy()
                o_pred = torch.sigmoid(onset_pred.squeeze(0)).detach().cpu().numpy()

                # Align to label length when available (last chunk may be shorter).
                t_lab = int(tr["Y_p"][ci].shape[-1])
                t_len = min(t_lab, p_pred.shape[-1], o_pred.shape[-1])
                time_offset = float(ci * config_mod.TIME_LENGTH)

                pred_notes_all.append(
                    frames_to_notes(
                        o_pred[:, :t_len],
                        p_pred[:, :t_len],
                        onset_th=onset_th,
                        frame_th=frame_th,
                        min_midi=config_mod.MIN_MIDI,
                        feature_rate=config_mod.FEATURE_RATE,
                        time_offset_sec=time_offset,
                    )
                )
                gt_notes_all.append(
                    frames_to_notes(
                        tr["Y_o"][ci][:, :t_len],
                        tr["Y_p"][ci][:, :t_len].astype(np.float32),
                        onset_th=0.5,
                        frame_th=0.5,
                        min_midi=config_mod.MIN_MIDI,
                        feature_rate=config_mod.FEATURE_RATE,
                        time_offset_sec=time_offset,
                    )
                )

            pred_notes = merge_notes(pred_notes_all)
            gt_notes = merge_notes(gt_notes_all)
            pred_midi = pred_dir / f"{tid}_pred.mid"
            gt_midi = gt_dir / f"{tid}_gt.mid"
            write_midi(
                pred_notes,
                pred_midi,
                instrument_name=f"{tid}_pred",
                program=int(args.program),
            )
            write_midi(
                gt_notes,
                gt_midi,
                instrument_name=f"{tid}_gt",
                program=int(args.program),
            )

            entry = {
                "track_id": tid,
                "n_chunks": len(tr["X"]),
                "n_pred_notes": len(pred_notes),
                "n_gt_notes": len(gt_notes),
                "pred_midi": str(pred_midi),
                "gt_midi": str(gt_midi),
                "program": int(args.program),
                "sf2": args.sf2,
            }

            if args.synthesize:
                pred_wav = wav_dir / f"{tid}_pred.wav"
                gt_wav = wav_dir / f"{tid}_gt.wav"
                sf2 = Path(args.sf2).resolve() if args.sf2 else None
                synthesize_wav(
                    pred_midi,
                    pred_wav,
                    sf2_path=sf2,
                    program=int(args.program),
                )
                synthesize_wav(
                    gt_midi,
                    gt_wav,
                    sf2_path=sf2,
                    program=int(args.program),
                )
                entry["pred_wav"] = str(pred_wav)
                entry["gt_wav"] = str(gt_wav)

            manifest["tracks"].append(entry)
            print(
                f"  [{tid}] pred_notes={len(pred_notes)} gt_notes={len(gt_notes)} "
                f"-> {pred_midi.name}"
            )

    man_path = out_dir / "manifest.json"
    with man_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote manifest: {man_path}")
    print("Done.")


if __name__ == "__main__":
    main()
