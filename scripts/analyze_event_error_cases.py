#!/usr/bin/env python3
"""3-seed Prior event error cases: TP/FP/FN + tremolo/glissando taxonomy."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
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
    TREMOLO_IDX,
    concat_event_lists_with_offsets,
    events_from_shared_onset,
    f1_from_counts,
    onset_for_class_event_extraction,
    onset_peak_indices,
)
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

GLISS_IDX = 4
ONSET_TH = 0.5
FRAME_TH = 0.5
ALIGN = 5
PITCH_TH = 0.5
OUT = ROOT / "runs/guzheng/_event_error_analysis_3seed.json"

JOBS = [
    {
        "name": "MERTech",
        "seed": 42,
        "run": ROOT / "runs/guzheng/2026-05-21_baseline",
        "ckpt": ROOT / "data/model/baseline/best_e_2225",
    },
    {
        "name": "MERTech",
        "seed": 2026,
        "run": ROOT / "runs/guzheng/2026-10-25_baseline_seed2026",
        "ckpt": ROOT / "runs/guzheng/2026-10-25_baseline_seed2026/best_e_980",
    },
    {
        "name": "MERTech",
        "seed": 2027,
        "run": ROOT / "runs/guzheng/2026-10-25_baseline_seed2027",
        "ckpt": ROOT / "runs/guzheng/2026-10-25_baseline_seed2027/best_e_1300",
    },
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
    return pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch


def _onset_1d(arr):
    a = np.asarray(arr, np.float32)
    if a.ndim == 2:
        a = a.reshape(-1)
    return a


def class_counts(pred_ipt, tar_ipt, pred_on, tar_on, class_idx, pred_pitch=None, tsos=False):
    refs, ests = [], []
    fr = float(config_mod.FEATURE_RATE)
    for i in range(len(pred_ipt)):
        p = np.asarray(pred_ipt[i], np.float32)
        t = np.asarray(tar_ipt[i], np.float32)
        po = _onset_1d(pred_on[i])
        to = _onset_1d(tar_on[i])
        t_len = min(p.shape[-1], t.shape[-1], po.shape[0], to.shape[0])
        dur = t_len / fr
        po_use = po[:t_len].reshape(1, -1)
        if tsos:
            pitch = None if pred_pitch is None else np.asarray(pred_pitch[i], np.float32)[:, :t_len]
            po_use = onset_for_class_event_extraction(
                po_use,
                p[:, :t_len],
                pitch,
                class_idx,
                for_estimates=True,
                tremolo_onset_suppress=True,
                tremolo_onset_suppress_pitch_th=PITCH_TH,
                onset_th=ONSET_TH,
                frame_th=FRAME_TH,
                tremolo_onset_suppress_align_lookback=ALIGN,
            )
        ref_i, ref_p = events_from_shared_onset(
            to[:t_len].reshape(1, -1),
            t[:, :t_len][class_idx : class_idx + 1],
            onset_th=ONSET_TH,
            frame_th=FRAME_TH,
        )
        est_i, est_p = events_from_shared_onset(
            po_use,
            p[:, :t_len][class_idx : class_idx + 1],
            onset_th=ONSET_TH,
            frame_th=FRAME_TH,
        )
        refs.append((ref_i, ref_p, dur))
        ests.append((est_i, est_p, dur))
    ref_i, ref_p = concat_event_lists_with_offsets(refs, gap_seconds=1.0)
    est_i, est_p = concat_event_lists_with_offsets(ests, gap_seconds=1.0)
    n_ref, n_est = int(ref_i.shape[0]), int(est_i.shape[0])
    if n_ref == 0 and n_est == 0:
        return {"n_ref": 0, "n_est": 0, "tp": 0, "fp": 0, "fn": 0, "f1": 0.0}
    matching = match_notes(
        ref_i, ref_p, est_i, est_p, onset_tolerance=0.05, pitch_tolerance=0, offset_ratio=None
    )
    tp = len(matching)
    return {
        "n_ref": n_ref,
        "n_est": n_est,
        "tp": int(tp),
        "fp": int(n_est - tp),
        "fn": int(n_ref - tp),
        "f1": float(f1_from_counts(tp, n_est - tp, n_ref - tp)),
    }


def classify_fn(gt_on, gt_off, onset, cls, fr):
    """gt times are chunk-local seconds."""
    t_len = int(cls.shape[0])
    left = max(0, int(round(gt_on * fr)))
    right = min(t_len, int(round(gt_off * fr)))
    if right <= left:
        right = min(t_len, left + 1)
    cov = float((cls[left:right] > FRAME_TH).mean()) if right > left else 0.0
    peaks = onset_peak_indices((onset > ONSET_TH).astype(np.uint8))
    in_gate = [int(p) for p in peaks if left <= p < right and cls[p] > FRAME_TH]
    in_span = [int(p) for p in peaks if left <= p < right]
    before = [int(p) for p in peaks if left - ALIGN <= p < left]
    if cov < 0.10:
        return "no_frames", round(cov, 3), None
    if in_gate:
        nearest = min(in_gate, key=lambda p: abs(p / fr - gt_on))
        dt_ms = (nearest / fr - gt_on) * 1000.0
        if abs(dt_ms) <= 50:
            return "matched_or_borderline", round(cov, 3), round(dt_ms, 1)
        if dt_ms > 50:
            return "late", round(cov, 3), round(dt_ms, 1)
        return "early_inside", round(cov, 3), round(dt_ms, 1)
    if before:
        src = max(before)
        dt_ms = (src / fr - gt_on) * 1000.0
        return "peak_before_gate", round(cov, 3), round(dt_ms, 1)
    if in_span:
        nearest = min(in_span, key=lambda p: abs(p / fr - gt_on))
        dt_ms = (nearest / fr - gt_on) * 1000.0
        return "peak_class_off", round(cov, 3), round(dt_ms, 1)
    return "no_peak", round(cov, 3), None


def chunk_cases_ok(pred_ipt, tar_ipt, pred_on, tar_on, class_idx, pred_pitch=None, tsos=False):
    fr = float(config_mod.FEATURE_RATE)
    gap = 1.0
    offset = 0.0
    rows = []
    for i in range(len(pred_ipt)):
        p = np.asarray(pred_ipt[i], np.float32)
        t = np.asarray(tar_ipt[i], np.float32)
        po = _onset_1d(pred_on[i])
        to = _onset_1d(tar_on[i])
        t_len = min(p.shape[-1], t.shape[-1], po.shape[0], to.shape[0])
        dur = t_len / fr
        po_use = po[:t_len].reshape(1, -1)
        if tsos:
            pitch = None if pred_pitch is None else np.asarray(pred_pitch[i], np.float32)[:, :t_len]
            po_use = onset_for_class_event_extraction(
                po_use,
                p[:, :t_len],
                pitch,
                class_idx,
                for_estimates=True,
                tremolo_onset_suppress=True,
                tremolo_onset_suppress_pitch_th=PITCH_TH,
                onset_th=ONSET_TH,
                frame_th=FRAME_TH,
                tremolo_onset_suppress_align_lookback=ALIGN,
            )
        ref_i, ref_p = events_from_shared_onset(
            to[:t_len].reshape(1, -1),
            t[: , :t_len][class_idx : class_idx + 1],
            onset_th=ONSET_TH,
            frame_th=FRAME_TH,
        )
        est_i, est_p = events_from_shared_onset(
            po_use,
            p[:, :t_len][class_idx : class_idx + 1],
            onset_th=ONSET_TH,
            frame_th=FRAME_TH,
        )
        n_ref, n_est = int(ref_i.shape[0]), int(est_i.shape[0])
        matched_ref = set()
        matched_est = set()
        if n_ref and n_est:
            matching = match_notes(
                ref_i, ref_p, est_i, est_p, onset_tolerance=0.05, pitch_tolerance=0, offset_ratio=None
            )
            for pair in matching:
                matched_ref.add(int(pair[0]))
                matched_est.add(int(pair[1]))
        onset_flat = np.asarray(po_use, np.float32).reshape(-1)[:t_len]
        cls = p[class_idx, :t_len]
        n_peaks_in_gt = 0
        peaks = onset_peak_indices((onset_flat > ONSET_TH).astype(np.uint8))
        for ridx in range(n_ref):
            gt_on, gt_off = float(ref_i[ridx, 0]), float(ref_i[ridx, 1])
            left = max(0, int(round(gt_on * fr)))
            right = min(t_len, int(round(gt_off * fr)))
            n_peaks_in_gt += int(((peaks >= left) & (peaks < right)).sum())
            rec = {
                "chunk": i,
                "global_on": round(offset + gt_on, 4),
                "t_on": round(gt_on, 4),
                "t_off": round(gt_off, 4),
                "dur": round(gt_off - gt_on, 4),
            }
            if ridx in matched_ref:
                est_j = [int(pair[1]) for pair in (matching if n_ref and n_est else []) if int(pair[0]) == ridx][0]
                dt_ms = (float(est_i[est_j, 0]) - gt_on) * 1000.0
                rec.update({"status": "TP", "reason": "tp", "cov": None, "dt_ms": round(dt_ms, 1)})
            else:
                reason, cov, dt_ms = classify_fn(gt_on, gt_off, onset_flat, cls, fr)
                rec.update({"status": "FN", "reason": reason, "cov": cov, "dt_ms": dt_ms})
            extra = 0
            for eidx in range(n_est):
                if eidx in matched_est:
                    continue
                eon, eoff = float(est_i[eidx, 0]), float(est_i[eidx, 1])
                if eon < gt_off and gt_on < eoff:
                    extra += 1
            rec["extra_overlap_fp"] = extra
            rec["n_est_chunk"] = n_est
            rec["n_ref_chunk"] = n_ref
            rows.append(rec)
        offset += dur + gap
    return rows


def eval_job(job, X, Y, Yo):
    cfg = resolve_config_for_run(job["run"])
    apply_experiment_config(cfg, run_dir=str(job["run"]))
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
    pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch = infer(model, processor, X, Y, Yo)
    del model
    torch.cuda.empty_cache()

    prior = {}
    for c, name in enumerate(IPT_NAMES):
        prior[name] = class_counts(pred_ipt, tar_ipt, pred_on, tar_on, c)
        print(f"  Prior {name}: {prior[name]}", flush=True)
    tsos_tr = class_counts(
        pred_ipt, tar_ipt, pred_on, tar_on, TREMOLO_IDX, pred_pitch=pred_pitch, tsos=True
    )
    print(f"  TSOS tremolo: {tsos_tr}", flush=True)
    trem_rows = chunk_cases_ok(
        pred_ipt, tar_ipt, pred_on, tar_on, TREMOLO_IDX, pred_pitch=pred_pitch, tsos=False
    )
    gliss_rows = chunk_cases_ok(
        pred_ipt, tar_ipt, pred_on, tar_on, GLISS_IDX, pred_pitch=pred_pitch, tsos=False
    )
    trem_fn = Counter(r["reason"] for r in trem_rows if r["status"] == "FN")
    gliss_fn = Counter(r["reason"] for r in gliss_rows if r["status"] == "FN")
    print(f"  tremolo FN taxonomy {dict(trem_fn)} n={len(trem_rows)}", flush=True)
    print(f"  glissando FN taxonomy {dict(gliss_fn)} n={len(gliss_rows)}", flush=True)
    return {
        "prior": prior,
        "prior_macro": float(np.mean([prior[n]["f1"] for n in IPT_NAMES])),
        "tsos_tremolo": tsos_tr,
        "tremolo_cases": trem_rows,
        "glissando_cases": gliss_rows,
        "tremolo_fn_taxonomy": dict(trem_fn),
        "glissando_fn_taxonomy": dict(gliss_fn),
    }


def pair_key(row):
    return (int(row["chunk"]), round(float(row["t_on"]), 3))


def main() -> None:
    cfg0 = resolve_config_for_run(JOBS[0]["run"])
    apply_experiment_config(cfg0, run_dir=str(JOBS[0]["run"]))
    print("loading test...", flush=True)
    X, Y, Yo = load_test()
    print(f"chunks={len(X)}", flush=True)
    models = {}
    for job in JOBS:
        key = f"{job['name']}_seed{job['seed']}"
        models[key] = eval_job(job, X, Y, Yo)

    # Exclusive FN: Guz FN & MERTech TP, same seed, same GT.
    exclusive = {}
    for seed in (42, 2026, 2027):
        mer = models[f"MERTech_seed{seed}"]
        guz = models[f"GuzPyramidNet_seed{seed}"]
        seed_ex = {}
        for cls_name, field in (("tremolo", "tremolo_cases"), ("glissando", "glissando_cases")):
            mer_map = {pair_key(r): r for r in mer[field]}
            guz_map = {pair_key(r): r for r in guz[field]}
            keys = sorted(set(mer_map) | set(guz_map))
            guz_only_fn = []
            mer_only_fn = []
            both_fn = []
            both_tp = 0
            for k in keys:
                m = mer_map.get(k)
                g = guz_map.get(k)
                if m is None or g is None:
                    continue
                if m["status"] == "TP" and g["status"] == "TP":
                    both_tp += 1
                elif m["status"] == "TP" and g["status"] == "FN":
                    guz_only_fn.append({"key": k, "guz": g, "mer": m})
                elif m["status"] == "FN" and g["status"] == "TP":
                    mer_only_fn.append({"key": k, "guz": g, "mer": m})
                else:
                    both_fn.append({"key": k, "guz": g, "mer": m})
            seed_ex[cls_name] = {
                "both_tp": both_tp,
                "guz_only_fn_n": len(guz_only_fn),
                "mer_only_fn_n": len(mer_only_fn),
                "both_fn_n": len(both_fn),
                "guz_only_fn": guz_only_fn,
                "mer_only_fn": mer_only_fn,
                "both_fn": both_fn,
            }
        exclusive[str(seed)] = seed_ex
        print(
            f"seed {seed} tremolo exclusive GuzFN={seed_ex['tremolo']['guz_only_fn_n']} "
            f"MerFN={seed_ex['tremolo']['mer_only_fn_n']} bothFN={seed_ex['tremolo']['both_fn_n']}",
            flush=True,
        )
        print(
            f"seed {seed} glissando exclusive GuzFN={seed_ex['glissando']['guz_only_fn_n']} "
            f"MerFN={seed_ex['glissando']['mer_only_fn_n']} bothFN={seed_ex['glissando']['both_fn_n']}",
            flush=True,
        )

    payload = {"jobs": JOBS, "models": models, "exclusive": exclusive}
    # jsonify tuples
    def conv(o):
        if isinstance(o, dict):
            return {str(k) if not isinstance(k, (str, int, float, bool, type(None))) else k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(x) for x in o]
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o

    OUT.write_text(json.dumps(conv(payload), indent=2, default=str))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
