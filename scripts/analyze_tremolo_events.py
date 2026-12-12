#!/usr/bin/env python
"""Offline analysis of tremolo (yaozhi) event errors.

Tremolo has high frame F1 but low event F1. Events are extracted per class
from the shared onset head: every onset rising edge where the class frame is
active opens an event, scored on onset only (50 ms tolerance). This script
finds where tremolo events are lost.

For one run (best checkpoint) and one split it reports:

1. Event F1 for tremolo under decode variants:
   - base            : project default decode
   - tsos            : tremolo onset suppression (same-pitch), lookback 0/3/5
   - oracle_onset    : GT onsets + predicted tremolo frames
   - oracle_frames   : predicted onsets + GT tremolo frames
2. Error taxonomy (mir_eval one-to-one matching, per chunk):
   FN (missed GT event):
     no_pred_onset      no predicted onset peak within tolerance
     trem_late          onset peak near, tremolo frame off at the peak but on later in the GT region
     trem_absent        onset peak near, tremolo never on in the GT region (class confusion)
     other              onset near and tremolo on, lost in one-to-one matching
   FP (spurious predicted event):
     inside_no_gt_onset inside a GT tremolo region with no GT onset near (extra onset = over-segmentation)
     outside            GT tremolo off at the onset (class confusion; GT class reported)
     other
3. Region stats: GT tremolo regions, GT onsets and predicted onset peaks per region.

  python scripts/analyze_tremolo_events.py --run runs/guzheng/<protocol>/<run> --split test

Predictions are cached in experiments/analysis/tremolo/cache/. Results go to
experiments/analysis/tremolo/<run>__<ckpt>__<split>.json.
"""
from __future__ import annotations

import argparse
import json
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
    find_best_checkpoint,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load  # noqa: E402
from metrics_ipt import (  # noqa: E402
    FEATURE_RATE,
    IPT_NAMES,
    _event_f1_for_class_concat,
    events_from_shared_onset,
    onset_peak_indices,
)
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

TREM = IPT_NAMES.index("tremolo")
TOL_S = 0.05


def predict(run_dir: Path, ckpt: Path, split: str, cache: Path):
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return [list(d[k]) for k in ("ipt", "tar", "pon", "ton", "pitch")]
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
    root = Path(config_mod.dataset_dir())
    X, Y, _, Y_o, _, _ = load(str(root / "data"), str(root / "labels"), [split], None, None)
    proc = Wav2Vec2FeatureExtractor.from_pretrained(config_mod.URL, trust_remote_code=True)
    ipt, tar, pon, ton, pit = [], [], [], [], []
    with torch.no_grad():
        for i, x in enumerate(X):
            data = proc(x, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt")[
                "input_values"
            ].float().to(config_mod.device)
            p_ipt, p_pitch, p_on = model(data)
            t = Y[i].shape[-1]
            ipt.append(torch.sigmoid(p_ipt.squeeze(0)).cpu().numpy()[:, :t])
            pit.append(torch.sigmoid(p_pitch.squeeze(0)).cpu().numpy()[:, :t])
            pon.append(torch.sigmoid(p_on.squeeze(0)).cpu().numpy()[:, :t])
            tar.append(np.asarray(Y[i][:, :t], dtype=np.float32))
            ton.append(np.asarray(Y_o[i][:, :t], dtype=np.float32))
    cache.parent.mkdir(parents=True, exist_ok=True)

    def obj(L):
        a = np.empty(len(L), dtype=object)
        for i, x in enumerate(L):
            a[i] = x
        return a

    np.savez(cache, ipt=obj(ipt), tar=obj(tar), pon=obj(pon), ton=obj(ton), pitch=obj(pit))
    return ipt, tar, pon, ton, pit


def regions(active: np.ndarray):
    d = np.diff(active.astype(np.int8), prepend=0, append=0)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def taxonomy(ipt, tar, pon, ton, on_th, fr_th):
    tol_f = int(np.floor(TOL_S * FEATURE_RATE))  # 3 frames at 75 Hz
    fn, fp = Counter(), Counter()
    fp_outside_cls = Counter()
    fn_absent_cls = Counter()
    fn_nearest = []
    n_ref = n_est = n_tp = 0
    reg_stats = []
    for P, Tg, Po, To in zip(ipt, tar, pon, ton):
        Po = Po.reshape(1, -1)
        To = To.reshape(1, -1)
        ref_i, ref_p = events_from_shared_onset(To, Tg[TREM:TREM + 1], on_th, fr_th)
        est_i, est_p = events_from_shared_onset(Po, P[TREM:TREM + 1], on_th, fr_th)
        n_ref += len(ref_i)
        n_est += len(est_i)
        m = match_notes(ref_i, ref_p, est_i, est_p, onset_tolerance=TOL_S, offset_ratio=None) if len(ref_i) and len(est_i) else []
        n_tp += len(m)
        mr = {a for a, _ in m}
        me = {b for _, b in m}
        pred_peaks = onset_peak_indices((Po[0] > on_th).astype(np.uint8))
        gt_peaks = onset_peak_indices((To[0] > on_th).astype(np.uint8))
        gt_trem = Tg[TREM] > fr_th
        pr_trem = P[TREM] > fr_th
        regs = regions(gt_trem)

        def region_of(t):
            for s, e in regs:
                if s <= t < e:
                    return s, e
            return None

        for k, (on, _) in enumerate(np.round(ref_i * FEATURE_RATE).astype(int)):
            if k in mr:
                continue
            near = [p for p in pred_peaks if abs(int(p) - on) <= tol_f]
            if not near:
                fn["no_pred_onset"] += 1
                if len(pred_peaks):
                    dd = [int(p) - int(on) for p in pred_peaks]
                    fn_nearest.append(min(dd, key=abs))
                else:
                    fn_nearest.append(None)
                continue
            if any(pr_trem[min(int(p), len(pr_trem) - 1)] for p in near):
                fn["other"] += 1
                continue
            r = region_of(on) or (on, on + 1)
            if pr_trem[r[0]:r[1]].any():
                fn["trem_late"] += 1
            else:
                fn["trem_absent"] += 1
                c = int(np.argmax(P[:, on]))
                fn_absent_cls[IPT_NAMES[c] if P[c, on] > fr_th else "none"] += 1
        for k, (on, _) in enumerate(np.round(est_i * FEATURE_RATE).astype(int)):
            if k in me:
                continue
            on = min(on, len(gt_trem) - 1)
            if gt_trem[on]:
                if not any(abs(int(g) - on) <= tol_f for g in gt_peaks):
                    r = region_of(on)
                    if r is not None and r[0] == 0:
                        fp["inside_region_from_chunk_start"] += 1
                    else:
                        fp["inside_no_gt_onset"] += 1
                else:
                    fp["other"] += 1
            else:
                fp["outside"] += 1
                act = [IPT_NAMES[c] for c in range(Tg.shape[0]) if Tg[c, on] > fr_th]
                fp_outside_cls["+".join(act) or "none"] += 1
        for s, e in regs:
            reg_stats.append({
                "start": s, "from_chunk_start": s == 0,
                "len_frames": e - s,
                "gt_onsets": int(sum(s <= g < e for g in gt_peaks)),
                "pred_onsets": int(sum(s <= p < e for p in pred_peaks)),
                "pred_trem_cover": float(pr_trem[s:e].mean()),
            })
    p = n_tp / n_est if n_est else 0.0
    r = n_tp / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "n_ref": n_ref, "n_est": n_est, "tp": n_tp, "precision": p, "recall": r, "f1": f,
        "fn": dict(fn), "fn_trem_absent_pred_class": dict(fn_absent_cls),
        "fn_no_onset_nearest_pred_peak_offset": fn_nearest,
        "fp": dict(fp), "fp_outside_gt_class": dict(fp_outside_cls),
        "regions": reg_stats,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", default=str(ROOT / "experiments" / "analysis" / "tremolo"))
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    ckpt = Path(args.checkpoint).resolve() if args.checkpoint else Path(find_best_checkpoint(str(run_dir)))
    name = run_dir.relative_to(ROOT / "runs").as_posix().replace("/", "__")
    out_dir = Path(args.out_dir)
    cache = out_dir / "cache" / f"{name}__{ckpt.name}__{args.split}.npz"
    ipt, tar, pon, ton, pit = predict(run_dir, ckpt, args.split, cache)
    cfg = resolve_config_for_run(run_dir)
    apply_experiment_config(cfg, run_dir=str(run_dir))
    on_th, fr_th = float(config_mod.EVAL_ONSET_THRESHOLD), float(config_mod.EVAL_FRAME_THRESHOLD)

    def ev(p_ipt, p_on, **kw):
        return _event_f1_for_class_concat(p_ipt, tar, p_on, ton, TREM, on_th, fr_th,
                                          onset_tolerance=TOL_S, pred_pitch_chunks=pit, **kw)

    variants = {"base": ev(ipt, pon)}
    for lb in (0, 3, 5):
        variants[f"tsos_lb{lb}"] = ev(ipt, pon, tremolo_onset_suppress=True,
                                      tremolo_onset_suppress_align_lookback=lb)
    variants["oracle_onset"] = ev(ipt, [t.reshape(1, -1) for t in ton])
    ipt_gt_trem = []
    for P, Tg in zip(ipt, tar):
        Q = P.copy()
        Q[TREM] = Tg[TREM]
        ipt_gt_trem.append(Q)
    variants["oracle_frames"] = ev(ipt_gt_trem, pon)

    tax = taxonomy(ipt, tar, pon, ton, on_th, fr_th)
    regs = tax.pop("regions")
    reg_summary = {
        "n_regions": len(regs),
        "mean_len_frames": float(np.mean([r["len_frames"] for r in regs])) if regs else 0.0,
        "gt_onsets_per_region": dict(Counter(r["gt_onsets"] for r in regs)),
        "pred_onsets_per_region": dict(Counter(r["pred_onsets"] for r in regs)),
        "from_chunk_start": int(sum(r["from_chunk_start"] for r in regs)),
        "mean_pred_trem_cover": float(np.mean([r["pred_trem_cover"] for r in regs])) if regs else 0.0,
    }
    res = {"run": str(run_dir), "checkpoint": ckpt.name, "split": args.split, "n_chunks": len(ipt),
           "onset_th": on_th, "frame_th": fr_th, "event_f1": variants, "taxonomy": tax,
           "regions": reg_summary, "region_list": regs}
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}__{ckpt.name}__{args.split}.json"
    out.write_text(json.dumps(res, indent=2))

    print(f"== {name} {ckpt.name} split={args.split} chunks={len(ipt)}")
    print("tremolo event F1: " + "  ".join(f"{k} {v*100:.1f}" for k, v in variants.items()))
    print(f"ref {tax['n_ref']}  est {tax['n_est']}  tp {tax['tp']}  P {tax['precision']*100:.1f}  "
          f"R {tax['recall']*100:.1f}  F1 {tax['f1']*100:.1f}")
    print(f"FN {tax['fn']}  trem_absent->pred {tax['fn_trem_absent_pred_class']}  "
          f"nearest pred peak offset (frames) {tax['fn_no_onset_nearest_pred_peak_offset']}")
    print(f"FP {tax['fp']}  outside->GT {tax['fp_outside_gt_class']}")
    print(f"regions {reg_summary}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
