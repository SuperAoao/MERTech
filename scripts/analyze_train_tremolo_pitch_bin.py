#!/usr/bin/env python3
"""Does TSOS argmax pick the yaozhi pitch or the overlapping second string?

Scans train/val/test CSVs for yaozhi intervals that overlap a different MIDI,
then dumps pitch-head top-1/top-2 on those spans (Guz 3 seeds + MERTech 42).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    apply_experiment_config,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load_test_tracks  # noqa: E402
from metrics_ipt import TREMOLO_IDX, dominant_pitch_bin, onset_peak_indices  # noqa: E402
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

JOBS = [
    {
        "name": "GuzPyramidNet",
        "seed": 42,
        "run": ROOT / "runs/guzheng/2026-07-22_fpt_tremolo_test_select",
        "ckpt": ROOT / "runs/guzheng/2026-07-22_fpt_tremolo_test_select/best_e_1050",
    },
    {
        "name": "GuzPyramidNet",
        "seed": 2026,
        "run": ROOT / "runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed2026",
        "ckpt": ROOT / "runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed2026/best_e_800",
    },
    {
        "name": "GuzPyramidNet",
        "seed": 2027,
        "run": ROOT / "runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed2027",
        "ckpt": ROOT / "runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed2027/best_e_1040",
    },
    {
        "name": "MERTech",
        "seed": 42,
        "run": ROOT / "runs/guzheng/2026-05-21_baseline",
        "ckpt": ROOT / "data/model/baseline/best_e_2225",
    },
]

ONSET_TH = 0.5
TREMOLO_TH = 0.5
PITCH_TH = 0.5
OUT_JSON = ROOT / "runs/guzheng/_train_tremolo_pitch_bin.json"


def dataset_paths():
    dataset_root = config_mod.dataset_dir()
    if not os.path.isabs(dataset_root):
        dataset_root = str(ROOT / dataset_root)
    return os.path.join(dataset_root, "data"), os.path.join(dataset_root, "labels")


def scan_overlaps(csv_dir: str):
    """Yaozhi intervals that strictly overlap a different MIDI (any IPT)."""
    cases = []
    n_yaozhi = {}
    for split in ("train", "validation", "test"):
        n_yaozhi[split] = 0
        split_dir = os.path.join(csv_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for path in sorted(Path(split_dir).glob("*.csv")):
            rows = []
            with path.open() as f:
                for row in csv.DictReader(f):
                    ipt = (row.get("IPT") or "").strip()
                    note_s = (row.get("note") or "").strip()
                    if not ipt or not note_s:
                        continue
                    rows.append(
                        {
                            "onset": float(row["onset_time"]),
                            "offset": float(row["offset_time"]),
                            "ipt": ipt,
                            "midi": int(float(note_s)),
                        }
                    )
            yao = [r for r in rows if r["ipt"] == "yaozhi"]
            n_yaozhi[split] += len(yao)
            for ev in yao:
                others = []
                for r in rows:
                    if r["midi"] == ev["midi"]:
                        continue
                    if r["onset"] < ev["offset"] and ev["onset"] < r["offset"]:
                        ov0 = max(r["onset"], ev["onset"])
                        ov1 = min(r["offset"], ev["offset"])
                        others.append(
                            {
                                "onset": r["onset"],
                                "offset": r["offset"],
                                "ipt": r["ipt"],
                                "midi": r["midi"],
                                "overlap_s": round(ov1 - ov0, 4),
                            }
                        )
                if not others:
                    continue
                cases.append(
                    {
                        "split": split,
                        "track": path.stem,
                        "yaozhi_onset": ev["onset"],
                        "yaozhi_offset": ev["offset"],
                        "yaozhi_midi": ev["midi"],
                        "others": others,
                    }
                )
    return cases, n_yaozhi


def concat_track(model, processor, track):
    pred_ipt, pred_on, pred_pitch, tar_pitch = [], [], [], []
    with torch.no_grad():
        for i, x in enumerate(track["X"]):
            data = (
                processor(
                    x, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt"
                )["input_values"]
                .float()
                .to(config_mod.device)
            )
            ipt, pitch, onset = model(data)
            t_len = int(track["Y"][i].shape[-1])
            pred_ipt.append(
                torch.sigmoid(ipt.squeeze(0)).detach().cpu().numpy()[:, :t_len]
            )
            pred_on.append(
                torch.sigmoid(onset.squeeze(0)).detach().cpu().numpy()[:, :t_len]
            )
            pred_pitch.append(
                torch.sigmoid(pitch.squeeze(0)).detach().cpu().numpy()[:, :t_len]
            )
            tar_pitch.append(np.asarray(track["Y_p"][i][:, :t_len], np.float32))
    return {
        "ipt": np.concatenate(pred_ipt, axis=1),
        "onset": np.concatenate(pred_on, axis=1),
        "pitch": np.concatenate(pred_pitch, axis=1),
        "tar_pitch": np.concatenate(tar_pitch, axis=1),
    }


def bin_of(midi: int) -> int:
    return int(midi) - int(config_mod.MIN_MIDI)


def analyze_case(case, pred, fr: float):
    t0 = case["yaozhi_onset"]
    t1 = case["yaozhi_offset"]
    left = max(0, int(round(t0 * fr)))
    right = min(pred["pitch"].shape[1], int(round(t1 * fr)))
    yao_bin = bin_of(case["yaozhi_midi"])
    other_midis = sorted({o["midi"] for o in case["others"]})
    other_bins = [bin_of(m) for m in other_midis]
    n_keys = pred["pitch"].shape[0]
    if yao_bin < 0 or yao_bin >= n_keys or right <= left:
        return {"error": "span_or_bin_out_of_range", "left": left, "right": right}

    pitch = pred["pitch"][:, left:right]
    trem = pred["ipt"][TREMOLO_IDX, left:right]
    onset = pred["onset"].reshape(-1)[left:right]
    tar = pred["tar_pitch"][:, left:right]

    argmax = pitch.argmax(axis=0)
    p_yao = pitch[yao_bin]
    p_oth = np.vstack([pitch[b] for b in other_bins]).max(axis=0)
    top2 = np.sort(pitch, axis=0)[-2:]
    margin_top = top2[1] - top2[0]

    n = int(pitch.shape[1])
    argmax_yao = int((argmax == yao_bin).sum())
    argmax_oth = int(np.isin(argmax, other_bins).sum())
    argmax_else = n - argmax_yao - argmax_oth
    both_gt = (tar[yao_bin] > 0.5) & np.any(
        np.vstack([tar[b] > 0.5 for b in other_bins]), axis=0
    )
    trem_on = trem > TREMOLO_TH
    n_trem = int(trem_on.sum())
    if n_trem:
        argmax_yao_trem = int(((argmax == yao_bin) & trem_on).sum())
        argmax_oth_trem = int((np.isin(argmax, other_bins) & trem_on).sum())
    else:
        argmax_yao_trem = 0
        argmax_oth_trem = 0

    peaks_local = onset_peak_indices((onset > ONSET_TH).astype(np.uint8))
    peak_rows = []
    n_peak_yao = n_peak_oth = n_peak_else = n_peak_below = 0
    for p in peaks_local.tolist():
        if trem[p] <= TREMOLO_TH:
            continue
        col = pitch[:, p]
        b1 = int(col.argmax())
        p1 = float(col[b1])
        order = np.argsort(col)
        b2 = int(order[-2])
        p2 = float(col[b2])
        pick = dominant_pitch_bin(pitch, p, PITCH_TH)
        if pick is None:
            n_peak_below += 1
            winner = "below_th"
        elif pick == yao_bin:
            n_peak_yao += 1
            winner = "yaozhi"
        elif pick in other_bins:
            n_peak_oth += 1
            winner = "other"
        else:
            n_peak_else += 1
            winner = "other_midi"
        peak_rows.append(
            {
                "t": round(t0 + p / fr, 4),
                "onset_p": round(float(onset[p]), 4),
                "tremolo_p": round(float(trem[p]), 4),
                "top1_midi": int(b1 + config_mod.MIN_MIDI),
                "top1_p": round(p1, 4),
                "top2_midi": int(b2 + config_mod.MIN_MIDI),
                "top2_p": round(p2, 4),
                "p_yaozhi": round(float(p_yao[p]), 4),
                "p_other": round(float(p_oth[p]), 4),
                "tsos_bin": None if pick is None else int(pick + config_mod.MIN_MIDI),
                "tsos_pick": winner,
            }
        )

    return {
        "n_frames": n,
        "n_gt_both_pitch": int(both_gt.sum()),
        "argmax_yaozhi": argmax_yao,
        "argmax_other": argmax_oth,
        "argmax_else": argmax_else,
        "argmax_yaozhi_frac": round(argmax_yao / n, 4) if n else 0.0,
        "argmax_other_frac": round(argmax_oth / n, 4) if n else 0.0,
        "n_pred_tremolo": n_trem,
        "argmax_yaozhi_when_tremolo": argmax_yao_trem,
        "argmax_other_when_tremolo": argmax_oth_trem,
        "mean_p_yaozhi": round(float(p_yao.mean()), 4),
        "mean_p_other": round(float(p_oth.mean()), 4),
        "mean_margin_yao_minus_oth": round(float((p_yao - p_oth).mean()), 4),
        "mean_top1_minus_top2": round(float(margin_top.mean()), 4),
        "frac_both_pred_gt05": round(
            float(((p_yao > PITCH_TH) & (p_oth > PITCH_TH)).mean()), 4
        ),
        "n_tsos_peaks": len(peak_rows),
        "n_tsos_pick_yaozhi": n_peak_yao,
        "n_tsos_pick_other": n_peak_oth,
        "n_tsos_pick_else": n_peak_else,
        "n_tsos_pick_below_th": n_peak_below,
        "peaks": peak_rows,
        "other_midis": other_midis,
    }


def eval_job(job, tracks_by_id, cases, fr: float):
    run_dir = job["run"]
    cfg = resolve_config_for_run(run_dir)
    apply_experiment_config(cfg, run_dir=str(run_dir))
    print(f"== {job['name']} seed={job['seed']} {job['ckpt']}", flush=True)
    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS
        * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    load_sslnet_state_dict(model, job["ckpt"])
    model.eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )
    needed = sorted({c["track"] for c in cases if c["split"] == "train"})
    preds = {}
    for tid in needed:
        print(f"  infer track {tid}", flush=True)
        preds[tid] = concat_track(model, processor, tracks_by_id[tid])
    del model
    torch.cuda.empty_cache()

    out_cases = []
    tot_peaks = tot_yao = tot_oth = tot_else = tot_below = 0
    tot_frames = tot_arg_yao = tot_arg_oth = 0
    tot_trem = tot_trem_yao = tot_trem_oth = 0
    for case in cases:
        if case["split"] != "train":
            continue
        stats = analyze_case(case, preds[case["track"]], fr)
        row = dict(case)
        row["stats"] = stats
        out_cases.append(row)
        if "error" in stats:
            continue
        tot_frames += stats["n_frames"]
        tot_arg_yao += stats["argmax_yaozhi"]
        tot_arg_oth += stats["argmax_other"]
        tot_trem += stats["n_pred_tremolo"]
        tot_trem_yao += stats["argmax_yaozhi_when_tremolo"]
        tot_trem_oth += stats["argmax_other_when_tremolo"]
        tot_peaks += stats["n_tsos_peaks"]
        tot_yao += stats["n_tsos_pick_yaozhi"]
        tot_oth += stats["n_tsos_pick_other"]
        tot_else += stats["n_tsos_pick_else"]
        tot_below += stats["n_tsos_pick_below_th"]
        print(
            f"  {case['track']} {case['yaozhi_onset']:.2f}-{case['yaozhi_offset']:.2f}s "
            f"yaozhi={case['yaozhi_midi']} other={stats.get('other_midis')} "
            f"argmax yao/oth/else={stats['argmax_yaozhi']}/{stats['argmax_other']}/{stats['argmax_else']} "
            f"p={stats['mean_p_yaozhi']:.3f}/{stats['mean_p_other']:.3f} "
            f"TSOS peaks yao/oth={stats['n_tsos_pick_yaozhi']}/{stats['n_tsos_pick_other']}",
            flush=True,
        )
    summary = {
        "n_overlap_events": len(out_cases),
        "n_frames": tot_frames,
        "argmax_yaozhi": tot_arg_yao,
        "argmax_other": tot_arg_oth,
        "argmax_yaozhi_frac": round(tot_arg_yao / tot_frames, 4) if tot_frames else 0.0,
        "argmax_other_frac": round(tot_arg_oth / tot_frames, 4) if tot_frames else 0.0,
        "n_pred_tremolo_frames": tot_trem,
        "argmax_yaozhi_when_tremolo": tot_trem_yao,
        "argmax_other_when_tremolo": tot_trem_oth,
        "n_tsos_peaks": tot_peaks,
        "n_tsos_pick_yaozhi": tot_yao,
        "n_tsos_pick_other": tot_oth,
        "n_tsos_pick_else": tot_else,
        "n_tsos_pick_below_th": tot_below,
    }
    print(f"  SUMMARY {summary}", flush=True)
    return {"summary": summary, "cases": out_cases}


def main() -> None:
    cfg0 = resolve_config_for_run(JOBS[0]["run"])
    apply_experiment_config(cfg0, run_dir=str(JOBS[0]["run"]))
    wav_dir, csv_dir = dataset_paths()
    cases, n_yaozhi = scan_overlaps(csv_dir)
    print("yaozhi counts:", n_yaozhi, flush=True)
    print(f"overlap (different MIDI) events: {len(cases)}", flush=True)
    for c in cases:
        oths = ", ".join(
            f"{o['ipt']}:{o['midi']}({o['overlap_s']}s)" for o in c["others"]
        )
        print(
            f"  {c['split']}/{c['track']} {c['yaozhi_onset']:.3f}-{c['yaozhi_offset']:.3f} "
            f"yaozhi {c['yaozhi_midi']} || {oths}",
            flush=True,
        )
    train_tracks = sorted({c["track"] for c in cases if c["split"] == "train"})
    print("loading train tracks...", flush=True)
    all_tracks = load_test_tracks(wav_dir, csv_dir, group="train")
    tracks_by_id = {t["track_id"]: t for t in all_tracks if t["track_id"] in set(train_tracks)}
    missing = [t for t in train_tracks if t not in tracks_by_id]
    if missing:
        raise RuntimeError(f"missing tracks: {missing}")
    del all_tracks
    fr = float(config_mod.FEATURE_RATE)
    payload = {
        "pitch_th": PITCH_TH,
        "tremolo_th": TREMOLO_TH,
        "onset_th": ONSET_TH,
        "min_midi": int(config_mod.MIN_MIDI),
        "n_yaozhi": n_yaozhi,
        "n_overlap_events_all_splits": len(cases),
        "overlap_events": [
            {
                "split": c["split"],
                "track": c["track"],
                "yaozhi_onset": c["yaozhi_onset"],
                "yaozhi_offset": c["yaozhi_offset"],
                "yaozhi_midi": c["yaozhi_midi"],
                "others": c["others"],
            }
            for c in cases
        ],
        "models": {},
    }
    for job in JOBS:
        key = f"{job['name']}_seed{job['seed']}"
        payload["models"][key] = eval_job(job, tracks_by_id, cases, fr)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print("wrote", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
