"""
IPT validation metrics: frame-level and event-level micro / macro F1.

Event-level evaluation follows eval_table1_guzheng.py:
shared onset + per-class IPT frames, mir_eval note matching with class encoded as pitch.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from mir_eval.transcription import precision_recall_f1_overlap as evaluate_notes
from mir_eval.util import midi_to_hz

from config import (
    FEATURE_RATE,
    NUM_LABELS,
    THRESHOLD_SWEEP_VALUES,
    TREMOLO_IDX,
)

from lib import (
    compute_metrics_with_note,
    compute_metrics_with_note_no_infer,
    extract_notes,
)

# Guzheng Tech99 IPT index order (matches load_data technique ids)
IPT_NAMES = [
    "vibrato",    # chanyin 0
    "plucks",     # boxian 1
    "UP",         # shanghua 2
    "DP",         # xiahua 3
    "glissando",  # huazhi 4
    "tremolo",    # yaozhi 5
    "PN",         # dianyin 6
]


def f1_from_counts(tp: float, fp: float, fn: float) -> float:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def accumulate_frame_counts(pred_bin: np.ndarray, tar_bin: np.ndarray) -> Tuple[int, int, int]:
    """pred_bin, tar_bin: (C, T) with values in {0, 1}."""
    tp = int(np.logical_and(pred_bin == 1, tar_bin == 1).sum())
    fp = int(np.logical_and(pred_bin == 1, tar_bin == 0).sum())
    fn = int(np.logical_and(pred_bin == 0, tar_bin == 1).sum())
    return tp, fp, fn


def prf_from_counts(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = f1_from_counts(tp, fp, fn)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _flatten_onset_1d(onset: np.ndarray) -> np.ndarray:
    """Normalize onset array to 1D float32 of length T."""
    arr = np.asarray(onset, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[0]
    elif arr.ndim > 2:
        raise ValueError(f"onset array must be 1D or (1, T), got shape {arr.shape}")
    return arr.reshape(-1)


def onset_peak_indices(onset_bin: np.ndarray) -> np.ndarray:
    """
    Rising-edge onset peaks (matches extract_notes onset_diff logic).
    onset_bin: (T,) values in {0, 1}.
    """
    m = onset_bin.astype(bool)
    if m.size == 0:
        return np.zeros((0,), dtype=np.int64)
    rising = np.zeros(m.shape[0], dtype=bool)
    rising[0] = m[0]
    if m.shape[0] > 1:
        rising[1:] = m[1:] & ~m[:-1]
    return np.flatnonzero(rising).astype(np.int64)


def match_onset_peaks(
    pred_peaks: np.ndarray,
    tar_peaks: np.ndarray,
    tolerance_frames: int,
) -> Tuple[int, int, int]:
    """
    Greedy one-to-one peak matching within ±tolerance_frames.
    Returns (tp, fp, fn).
    """
    pred_peaks = np.asarray(pred_peaks, dtype=np.int64).reshape(-1)
    tar_peaks = np.asarray(tar_peaks, dtype=np.int64).reshape(-1)
    if tar_peaks.size == 0 and pred_peaks.size == 0:
        return 0, 0, 0

    pred_used = np.zeros(pred_peaks.shape[0], dtype=bool)
    tp = 0
    for t_peak in tar_peaks:
        if pred_peaks.size == 0:
            break
        dist = np.abs(pred_peaks - t_peak)
        order = np.argsort(dist)
        matched = False
        for j in order:
            if pred_used[j]:
                continue
            if dist[j] <= tolerance_frames:
                pred_used[j] = True
                tp += 1
                matched = True
                break
        if not matched:
            pass  # counted as fn below

    fn = int(tar_peaks.size) - tp
    fp = int(pred_peaks.size) - tp
    return tp, fp, fn


def evaluate_onset_chunks(
    pred_onset_chunks: Sequence[np.ndarray],
    tar_onset_chunks: Sequence[np.ndarray],
    *,
    onset_th: float = 0.5,
    tar_th: float = 0.5,
    peak_tolerance_seconds: float = 0.05,
) -> Dict:
    """
    Shared-onset head metrics on validation / test chunks.

    - frame: per-frame binary onset activation (micro P/R/F1)
    - peak: rising-edge onset peaks with tolerance (drives event segmentation)
    """
    assert len(pred_onset_chunks) == len(tar_onset_chunks)
    tolerance_frames = max(0, int(round(peak_tolerance_seconds * FEATURE_RATE)))

    frame_tp = frame_fp = frame_fn = 0
    peak_tp = peak_fp = peak_fn = 0
    n_tar_peaks = n_pred_peaks = 0

    for pred_onset, tar_onset in zip(pred_onset_chunks, tar_onset_chunks):
        pred_1d = _flatten_onset_1d(pred_onset)
        tar_1d = _flatten_onset_1d(tar_onset)
        t_len = min(pred_1d.shape[0], tar_1d.shape[0])
        pred_1d = pred_1d[:t_len]
        tar_1d = tar_1d[:t_len]

        pred_bin = (pred_1d > onset_th).astype(np.uint8)
        tar_bin = (tar_1d > tar_th).astype(np.uint8)

        tp, fp, fn = accumulate_frame_counts(
            pred_bin.reshape(1, -1),
            tar_bin.reshape(1, -1),
        )
        frame_tp += tp
        frame_fp += fp
        frame_fn += fn

        pred_peaks = onset_peak_indices(pred_bin)
        tar_peaks = onset_peak_indices(tar_bin)
        n_pred_peaks += int(pred_peaks.size)
        n_tar_peaks += int(tar_peaks.size)
        ptp, pfp, pfn = match_onset_peaks(pred_peaks, tar_peaks, tolerance_frames)
        peak_tp += ptp
        peak_fp += pfp
        peak_fn += pfn

    return {
        "frame": prf_from_counts(frame_tp, frame_fp, frame_fn),
        "peak": prf_from_counts(peak_tp, peak_fp, peak_fn),
        "threshold": float(onset_th),
        "tar_threshold": float(tar_th),
        "peak_tolerance_seconds": float(peak_tolerance_seconds),
        "peak_tolerance_frames": int(tolerance_frames),
        "n_chunks": len(pred_onset_chunks),
        "n_pred_peaks": n_pred_peaks,
        "n_tar_peaks": n_tar_peaks,
    }


def dominant_pitch_bin(
    pitch_prob: np.ndarray,
    frame_idx: int,
    pitch_th: float,
) -> Optional[int]:
    """Argmax pitch bin at frame_idx; None if below threshold or empty."""
    if pitch_prob.ndim != 2 or pitch_prob.shape[1] <= frame_idx:
        return None
    col = pitch_prob[:, frame_idx]
    if col.size == 0:
        return None
    bin_idx = int(col.argmax())
    if float(col[bin_idx]) <= pitch_th:
        return None
    return bin_idx


def align_onset_peaks_into_tremolo(
    onset_prob: np.ndarray,
    tremolo_prob: np.ndarray,
    *,
    onset_th: float,
    tremolo_th: float,
    lookback_frames: int,
) -> np.ndarray:
    """
    If a tremolo region has no rising-edge peak inside, move the latest onset peak
    in ``[start - lookback, start)`` onto the region start (eval decode only).

    Addresses the common failure where the shared onset fires a few frames before
    tremolo frame activation, so ``extract_notes`` never opens a tremolo event.
    """
    if lookback_frames <= 0:
        return np.asarray(onset_prob, dtype=np.float32)

    orig_shape = onset_prob.shape
    out = np.asarray(onset_prob, dtype=np.float32).copy()
    if out.ndim == 1:
        out = out.reshape(1, -1)

    o = out.reshape(-1)
    tr = np.asarray(tremolo_prob, dtype=np.float32).reshape(-1)
    t_len = min(o.shape[0], tr.shape[0])
    if t_len == 0:
        return np.asarray(onset_prob, dtype=np.float32)

    o = o[:t_len].copy()
    tr = tr[:t_len]
    trem = tr > tremolo_th
    d = np.diff(trem.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    peaks = set(onset_peak_indices((o > onset_th).astype(np.uint8)).tolist())

    for start, end in zip(starts.tolist(), ends.tolist()):
        if any(start <= p < end for p in peaks):
            continue
        cands = [p for p in peaks if start - lookback_frames <= p < start]
        if not cands:
            continue
        src = max(cands)
        src_val = float(o[src])
        # Clear rising edge at src (and avoid leaving a plateau that still peaks).
        o[src] = min(o[src], onset_th)
        if start > 0:
            o[start - 1] = min(o[start - 1], onset_th)
        o[start] = max(src_val, onset_th + 1e-3)
        peaks.discard(src)
        peaks.add(start)

    out.reshape(-1)[:t_len] = o
    if len(orig_shape) == 1:
        return out.reshape(-1)
    return out


def suppress_tremolo_onsets_same_pitch(
    onset_prob: np.ndarray,
    tremolo_prob: np.ndarray,
    pitch_prob: np.ndarray,
    onset_th: float,
    tremolo_th: float,
    pitch_th: float = 0.5,
) -> np.ndarray:
    """
    Drop onset rising edges that continue an active tremolo event at the same pitch.

    Only affects event segmentation input; original onset probabilities elsewhere unchanged
    except at suppressed peak frames (zeroed).
    """
    orig_shape = onset_prob.shape
    out = np.asarray(onset_prob, dtype=np.float32).copy()
    if out.ndim == 1:
        out = out.reshape(1, -1)

    o = out.reshape(-1)
    tr = np.asarray(tremolo_prob, dtype=np.float32).reshape(-1)
    pitch = np.asarray(pitch_prob, dtype=np.float32)
    if pitch.ndim != 2:
        raise ValueError(f"pitch_prob must be 2D (P, T), got shape {pitch.shape}")

    t_len = min(o.shape[0], tr.shape[0], pitch.shape[1])
    if t_len == 0:
        return np.asarray(onset_prob, dtype=np.float32)

    o = o[:t_len]
    tr = tr[:t_len]
    pitch = pitch[:, :t_len]
    out_flat = o.copy()

    onset_bin = (o > onset_th).astype(np.uint8)
    peaks = onset_peak_indices(onset_bin)

    in_event = False
    event_pitch: Optional[int] = None
    last_pos = 0

    for peak in peaks:
        p = int(peak)
        if p >= t_len:
            continue

        if last_pos < p:
            gap_seg = tr[last_pos:p]
            if gap_seg.size > 0 and np.any(gap_seg <= tremolo_th):
                in_event = False
                event_pitch = None

        if tr[p] <= tremolo_th:
            last_pos = p + 1
            continue

        pitch_p = dominant_pitch_bin(pitch, p, pitch_th)
        suppress = (
            in_event
            and pitch_p is not None
            and event_pitch is not None
            and pitch_p == event_pitch
        )

        if suppress:
            out_flat[p] = 0.0
        else:
            in_event = True
            event_pitch = pitch_p

        last_pos = p + 1

    out.reshape(-1)[:t_len] = out_flat
    if len(orig_shape) == 1:
        return out.reshape(-1)
    return out


def onset_for_class_event_extraction(
    onset_prob: np.ndarray,
    ipt_prob: np.ndarray,
    pitch_prob: Optional[np.ndarray],
    class_idx: int,
    *,
    for_estimates: bool,
    tremolo_onset_suppress: bool,
    tremolo_onset_suppress_pitch_th: float,
    onset_th: float,
    frame_th: float,
    tremolo_onset_suppress_align_lookback: int = 0,
) -> np.ndarray:
    """Optionally apply tremolo onset suppression before per-class event extraction."""
    if (
        for_estimates
        and class_idx == TREMOLO_IDX
        and tremolo_onset_suppress
        and pitch_prob is not None
    ):
        tremolo_ch = ipt_prob[TREMOLO_IDX : TREMOLO_IDX + 1]
        aligned = align_onset_peaks_into_tremolo(
            onset_prob,
            tremolo_ch,
            onset_th=onset_th,
            tremolo_th=frame_th,
            lookback_frames=int(tremolo_onset_suppress_align_lookback),
        )
        return suppress_tremolo_onsets_same_pitch(
            aligned,
            tremolo_ch,
            pitch_prob,
            onset_th=onset_th,
            tremolo_th=frame_th,
            pitch_th=tremolo_onset_suppress_pitch_th,
        )
    return onset_prob


def events_from_shared_onset(
    onset_prob: np.ndarray,
    frame_prob: np.ndarray,
    onset_th: float = 0.5,
    frame_th: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    onset_prob: (1, T) or (T,) probabilities
    frame_prob: (C, T) probabilities
    Returns (intervals_seconds, pitches_hz) for mir_eval.
    """
    if onset_prob.ndim == 1:
        onset_prob = onset_prob.reshape(1, -1)
    pitches, intervals = extract_notes(
        torch.from_numpy(onset_prob.astype(np.float32)).transpose(-1, -2),
        torch.from_numpy(frame_prob.astype(np.float32)).transpose(-1, -2),
        onset_threshold=onset_th,
        frame_threshold=frame_th,
    )
    if intervals.size == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    intervals = (intervals / FEATURE_RATE).reshape(-1, 2)
    pitches_hz = np.array([midi_to_hz(21 + int(p)) for p in pitches], dtype=np.float64)
    return intervals.astype(np.float64), pitches_hz


def concat_event_lists_with_offsets(
    per_chunk_events: Sequence[Tuple[np.ndarray, np.ndarray, float]],
    gap_seconds: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate (intervals, pitches, duration_sec) lists with time offsets."""
    all_intervals: List[np.ndarray] = []
    all_pitches: List[np.ndarray] = []
    offset = 0.0
    for intervals, pitches, dur in per_chunk_events:
        if intervals.shape[0] > 0:
            shifted = intervals.copy()
            shifted[:, 0] += offset
            shifted[:, 1] += offset
            all_intervals.append(shifted)
            all_pitches.append(pitches)
        offset += float(dur) + float(gap_seconds)
    if not all_intervals:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.concatenate(all_intervals, axis=0), np.concatenate(all_pitches, axis=0)


def _frame_th_for_class(
    c: int,
    frame_th: float,
    frame_th_per_class: Optional[Sequence[float]],
) -> float:
    if frame_th_per_class is not None:
        return float(frame_th_per_class[c])
    return float(frame_th)


def _onset_th_for_class(
    c: int,
    onset_th: float,
    onset_th_per_class: Optional[Sequence[float]],
) -> float:
    if onset_th_per_class is not None:
        return float(onset_th_per_class[c])
    return float(onset_th)


def evaluate_ipt_chunks(
    pred_ipt_chunks: Sequence[np.ndarray],
    tar_ipt_chunks: Sequence[np.ndarray],
    pred_onset_chunks: Sequence[np.ndarray],
    tar_onset_chunks: Sequence[np.ndarray],
    onset_th: float = 0.5,
    frame_th: float = 0.5,
    onset_tolerance: float = 0.05,
    event_gap_seconds: float = 1.0,
    frame_th_per_class: Optional[Sequence[float]] = None,
    onset_th_per_class: Optional[Sequence[float]] = None,
    return_chunk_event_f1: bool = False,
    pred_pitch_chunks: Optional[Sequence[np.ndarray]] = None,
    tremolo_onset_suppress: bool = False,
    tremolo_onset_suppress_pitch_th: float = 0.5,
    tremolo_onset_suppress_align_lookback: int = 0,
) -> Dict:
    """
    Compute frame / event MI-F1 and MA-F1 on validation chunks.

    Each chunk: pred_ipt (C, T), tar_ipt (C, T), onset (1, T).
    """
    assert len(pred_ipt_chunks) == len(tar_ipt_chunks) == len(pred_onset_chunks) == len(tar_onset_chunks)
    n_chunks = len(pred_ipt_chunks)

    frame_tp = frame_fp = frame_fn = 0
    frame_tp_c = np.zeros((NUM_LABELS,), dtype=np.int64)
    frame_fp_c = np.zeros((NUM_LABELS,), dtype=np.int64)
    frame_fn_c = np.zeros((NUM_LABELS,), dtype=np.int64)

    ref_events_all: List[Tuple[np.ndarray, np.ndarray, float]] = []
    est_events_all: List[Tuple[np.ndarray, np.ndarray, float]] = []
    ref_events_c: List[List[Tuple[np.ndarray, np.ndarray, float]]] = [[] for _ in range(NUM_LABELS)]
    est_events_c: List[List[Tuple[np.ndarray, np.ndarray, float]]] = [[] for _ in range(NUM_LABELS)]
    chunk_event_f1: List[List[float]] = (
        [[0.0] * NUM_LABELS for _ in range(n_chunks)] if return_chunk_event_f1 else []
    )

    for i in range(n_chunks):
        pred_IPT = np.asarray(pred_ipt_chunks[i], dtype=np.float32)
        tar_IPT = np.asarray(tar_ipt_chunks[i], dtype=np.float32)
        pred_onset = np.asarray(pred_onset_chunks[i], dtype=np.float32)
        tar_onset = np.asarray(tar_onset_chunks[i], dtype=np.float32)

        if pred_IPT.ndim == 1:
            pred_IPT = pred_IPT.reshape(1, -1)
        if tar_IPT.ndim == 1:
            tar_IPT = tar_IPT.reshape(1, -1)
        if pred_onset.ndim == 1:
            pred_onset = pred_onset.reshape(1, -1)
        if tar_onset.ndim == 1:
            tar_onset = tar_onset.reshape(1, -1)

        t_len = min(pred_IPT.shape[-1], tar_IPT.shape[-1])
        pred_IPT = pred_IPT[:, :t_len]
        tar_IPT = tar_IPT[:, :t_len]
        pred_onset = pred_onset[:, :t_len]
        tar_onset = tar_onset[:, :t_len]

        pitch_est = None
        if pred_pitch_chunks is not None:
            pitch_est = np.asarray(pred_pitch_chunks[i], dtype=np.float32)
            if pitch_est.ndim == 1:
                pitch_est = pitch_est.reshape(1, -1)
            pitch_est = pitch_est[:, :t_len]

        pred_bin = np.zeros_like(pred_IPT, dtype=np.uint8)
        tar_bin = (tar_IPT > 0.5).astype(np.uint8)
        for c in range(NUM_LABELS):
            th_c = _frame_th_for_class(c, frame_th, frame_th_per_class)
            pred_bin[c] = (pred_IPT[c] > th_c).astype(np.uint8)

        tp, fp, fn = accumulate_frame_counts(pred_bin, tar_bin)
        frame_tp += tp
        frame_fp += fp
        frame_fn += fn
        for c in range(NUM_LABELS):
            tpc, fpc, fnc = accumulate_frame_counts(pred_bin[c : c + 1], tar_bin[c : c + 1])
            frame_tp_c[c] += tpc
            frame_fp_c[c] += fpc
            frame_fn_c[c] += fnc

        dur_sec = t_len / float(FEATURE_RATE)
        ref_int, ref_pitch = events_from_shared_onset(
            tar_onset, tar_IPT, onset_th=onset_th, frame_th=frame_th
        )
        est_int, est_pitch = events_from_shared_onset(
            pred_onset, pred_IPT, onset_th=onset_th, frame_th=frame_th
        )
        ref_events_all.append((ref_int, ref_pitch, dur_sec))
        est_events_all.append((est_int, est_pitch, dur_sec))

        for c in range(NUM_LABELS):
            oth = _onset_th_for_class(c, onset_th, onset_th_per_class)
            fth = _frame_th_for_class(c, frame_th, frame_th_per_class)
            ref_i_c, ref_p_c = events_from_shared_onset(
                tar_onset, tar_IPT[c : c + 1], onset_th=oth, frame_th=fth
            )
            onset_est_c = onset_for_class_event_extraction(
                pred_onset,
                pred_IPT,
                pitch_est,
                c,
                for_estimates=True,
                tremolo_onset_suppress=tremolo_onset_suppress,
                tremolo_onset_suppress_pitch_th=tremolo_onset_suppress_pitch_th,
                tremolo_onset_suppress_align_lookback=tremolo_onset_suppress_align_lookback,
                onset_th=oth,
                frame_th=fth,
            )
            est_i_c, est_p_c = events_from_shared_onset(
                onset_est_c, pred_IPT[c : c + 1], onset_th=oth, frame_th=fth
            )
            ref_events_c[c].append((ref_i_c, ref_p_c, dur_sec))
            est_events_c[c].append((est_i_c, est_p_c, dur_sec))
            if return_chunk_event_f1:
                if ref_i_c.shape[0] == 0 and est_i_c.shape[0] == 0:
                    chunk_event_f1[i][c] = 0.0
                else:
                    _, _, f_ch, _ = evaluate_notes(
                        ref_i_c,
                        ref_p_c,
                        est_i_c,
                        est_p_c,
                        offset_ratio=None,
                        onset_tolerance=onset_tolerance,
                        pitch_tolerance=0,
                    )
                    chunk_event_f1[i][c] = float(f_ch)

    frame_mi_f1 = f1_from_counts(frame_tp, frame_fp, frame_fn)
    frame_class_f1 = [
        f1_from_counts(int(frame_tp_c[c]), int(frame_fp_c[c]), int(frame_fn_c[c]))
        for c in range(NUM_LABELS)
    ]
    frame_ma_f1 = float(np.mean(frame_class_f1)) if frame_class_f1 else 0.0

    ref_int_all, ref_pitch_all = concat_event_lists_with_offsets(
        ref_events_all, gap_seconds=event_gap_seconds
    )
    est_int_all, est_pitch_all = concat_event_lists_with_offsets(
        est_events_all, gap_seconds=event_gap_seconds
    )
    if ref_int_all.shape[0] == 0 and est_int_all.shape[0] == 0:
        event_mi_f1 = 0.0
    else:
        _, _, event_mi_f1, _ = evaluate_notes(
            ref_int_all,
            ref_pitch_all,
            est_int_all,
            est_pitch_all,
            offset_ratio=None,
            onset_tolerance=onset_tolerance,
            pitch_tolerance=0,
        )

    event_class_f1: List[float] = []
    for c in range(NUM_LABELS):
        ref_i, ref_p = concat_event_lists_with_offsets(
            ref_events_c[c], gap_seconds=event_gap_seconds
        )
        est_i, est_p = concat_event_lists_with_offsets(
            est_events_c[c], gap_seconds=event_gap_seconds
        )
        if ref_i.shape[0] == 0 and est_i.shape[0] == 0:
            event_class_f1.append(0.0)
            continue
        _, _, f_c, _ = evaluate_notes(
            ref_i,
            ref_p,
            est_i,
            est_p,
            offset_ratio=None,
            onset_tolerance=onset_tolerance,
            pitch_tolerance=0,
        )
        event_class_f1.append(float(f_c))
    event_ma_f1 = float(np.mean(event_class_f1)) if event_class_f1 else 0.0

    return {
        "frame": {
            "micro_f1": frame_mi_f1,
            "macro_f1": frame_ma_f1,
            "per_class_f1": frame_class_f1,
        },
        "event": {
            "micro_f1": event_mi_f1,
            "macro_f1": event_ma_f1,
            "per_class_f1": event_class_f1,
        },
        "thresholds": {
            "onset": onset_th,
            "frame": frame_th,
            "onset_per_class": list(onset_th_per_class) if onset_th_per_class else None,
            "frame_per_class": list(frame_th_per_class) if frame_th_per_class else None,
            "onset_tolerance": onset_tolerance,
            "tremolo_onset_suppress": tremolo_onset_suppress,
            "tremolo_onset_suppress_pitch_th": tremolo_onset_suppress_pitch_th,
            "tremolo_onset_suppress_align_lookback": tremolo_onset_suppress_align_lookback,
        },
        "n_chunks": n_chunks,
        "chunk_event_f1": chunk_event_f1,
    }


def _event_f1_for_class_concat(
    pred_ipt_chunks: Sequence[np.ndarray],
    tar_ipt_chunks: Sequence[np.ndarray],
    pred_onset_chunks: Sequence[np.ndarray],
    tar_onset_chunks: Sequence[np.ndarray],
    class_idx: int,
    onset_th: float,
    frame_th: float,
    onset_tolerance: float = 0.05,
    event_gap_seconds: float = 1.0,
    pred_pitch_chunks: Optional[Sequence[np.ndarray]] = None,
    tremolo_onset_suppress: bool = False,
    tremolo_onset_suppress_pitch_th: float = 0.5,
    tremolo_onset_suppress_align_lookback: int = 0,
) -> float:
    ref_events_c: List[Tuple[np.ndarray, np.ndarray, float]] = []
    est_events_c: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for i in range(len(pred_ipt_chunks)):
        pred_IPT = np.asarray(pred_ipt_chunks[i], dtype=np.float32)
        tar_IPT = np.asarray(tar_ipt_chunks[i], dtype=np.float32)
        pred_onset = np.asarray(pred_onset_chunks[i], dtype=np.float32)
        tar_onset = np.asarray(tar_onset_chunks[i], dtype=np.float32)
        if pred_onset.ndim == 1:
            pred_onset = pred_onset.reshape(1, -1)
        if tar_onset.ndim == 1:
            tar_onset = tar_onset.reshape(1, -1)
        t_len = min(pred_IPT.shape[-1], tar_IPT.shape[-1])
        dur_sec = t_len / float(FEATURE_RATE)
        pitch_est = None
        if pred_pitch_chunks is not None:
            pitch_est = np.asarray(pred_pitch_chunks[i], dtype=np.float32)
            if pitch_est.ndim == 1:
                pitch_est = pitch_est.reshape(1, -1)
            pitch_est = pitch_est[:, :t_len]
        ref_i, ref_p = events_from_shared_onset(
            tar_onset[:, :t_len],
            tar_IPT[:, :t_len][class_idx : class_idx + 1],
            onset_th=onset_th,
            frame_th=frame_th,
        )
        onset_est = onset_for_class_event_extraction(
            pred_onset[:, :t_len],
            pred_IPT[:, :t_len],
            pitch_est,
            class_idx,
            for_estimates=True,
            tremolo_onset_suppress=tremolo_onset_suppress,
            tremolo_onset_suppress_pitch_th=tremolo_onset_suppress_pitch_th,
                tremolo_onset_suppress_align_lookback=tremolo_onset_suppress_align_lookback,
            onset_th=onset_th,
            frame_th=frame_th,
        )
        est_i, est_p = events_from_shared_onset(
            onset_est,
            pred_IPT[:, :t_len][class_idx : class_idx + 1],
            onset_th=onset_th,
            frame_th=frame_th,
        )
        ref_events_c.append((ref_i, ref_p, dur_sec))
        est_events_c.append((est_i, est_p, dur_sec))
    ref_i, ref_p = concat_event_lists_with_offsets(ref_events_c, gap_seconds=event_gap_seconds)
    est_i, est_p = concat_event_lists_with_offsets(est_events_c, gap_seconds=event_gap_seconds)
    if ref_i.shape[0] == 0 and est_i.shape[0] == 0:
        return 0.0
    _, _, f1, _ = evaluate_notes(
        ref_i,
        ref_p,
        est_i,
        est_p,
        offset_ratio=None,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=0,
    )
    return float(f1)


def sweep_thresholds_per_class(
    pred_ipt_chunks: Sequence[np.ndarray],
    tar_ipt_chunks: Sequence[np.ndarray],
    pred_onset_chunks: Sequence[np.ndarray],
    tar_onset_chunks: Sequence[np.ndarray],
    grid: Optional[Sequence[float]] = None,
    onset_tolerance: float = 0.05,
    event_gap_seconds: float = 1.0,
    focus_classes: Optional[Sequence[int]] = None,
    pred_pitch_chunks: Optional[Sequence[np.ndarray]] = None,
    tremolo_onset_suppress: bool = False,
    tremolo_onset_suppress_pitch_th: float = 0.5,
    tremolo_onset_suppress_align_lookback: int = 0,
) -> Dict:
    """Grid search onset_th x frame_th per class; maximize class event F1."""
    if grid is None:
        grid = list(THRESHOLD_SWEEP_VALUES)
    classes = list(range(NUM_LABELS)) if focus_classes is None else list(focus_classes)

    best_onset = [0.5] * NUM_LABELS
    best_frame = [0.5] * NUM_LABELS
    best_f1 = [0.0] * NUM_LABELS
    sweep_log: Dict[str, Dict] = {}

    for c in classes:
        best_f1_c = -1.0
        best_ot, best_ft = 0.5, 0.5
        for onset_th in grid:
            for frame_th in grid:
                f1 = _event_f1_for_class_concat(
                    pred_ipt_chunks,
                    tar_ipt_chunks,
                    pred_onset_chunks,
                    tar_onset_chunks,
                    c,
                    float(onset_th),
                    float(frame_th),
                    onset_tolerance=onset_tolerance,
                    event_gap_seconds=event_gap_seconds,
                    pred_pitch_chunks=pred_pitch_chunks,
                    tremolo_onset_suppress=tremolo_onset_suppress,
                    tremolo_onset_suppress_pitch_th=tremolo_onset_suppress_pitch_th,
                tremolo_onset_suppress_align_lookback=tremolo_onset_suppress_align_lookback,
                )
                if f1 > best_f1_c:
                    best_f1_c, best_ot, best_ft = f1, float(onset_th), float(frame_th)
        best_onset[c] = best_ot
        best_frame[c] = best_ft
        best_f1[c] = best_f1_c
        sweep_log[IPT_NAMES[c]] = {
            "best_onset_th": best_ot,
            "best_frame_th": best_ft,
            "best_event_f1": best_f1_c,
        }

    return {
        "onset_th_per_class": best_onset,
        "frame_th_per_class": best_frame,
        "event_f1_per_class": best_f1,
        "grid": list(grid),
        "per_class": sweep_log,
    }


def _concat_chunks(chunks: Sequence[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.zeros((NUM_LABELS, 0), dtype=np.float32)
    return np.concatenate([np.asarray(c) for c in chunks], axis=-1)


def evaluate_note_prepost(
    pred_ipt_chunks: Sequence[np.ndarray],
    tar_ipt_chunks: Sequence[np.ndarray],
    pred_onset_chunks: Sequence[np.ndarray],
    tar_onset_chunks: Sequence[np.ndarray],
    onset_th: float = 0.5,
    frame_th: float = 0.5,
) -> Dict:
    """
    Before post-processing: no onset inference (IPT-only events).
    After post-processing: shared onset + IPT frames (paper pipeline).
    """
    pred_IPT = _concat_chunks(pred_ipt_chunks)
    tar_IPT = _concat_chunks(tar_ipt_chunks)
    pred_onset = _concat_chunks(pred_onset_chunks)
    tar_onset = _concat_chunks(tar_onset_chunks)
    if pred_onset.shape[0] > 1:
        pred_onset = pred_onset[:1]
    if tar_onset.shape[0] > 1:
        tar_onset = tar_onset[:1]

    pred_bin = pred_IPT.copy()
    pred_bin[pred_bin > frame_th] = 1
    pred_bin[pred_bin <= frame_th] = 0
    pred_onset_bin = pred_onset.copy()
    pred_onset_bin[pred_onset_bin > onset_th] = 1
    pred_onset_bin[pred_onset_bin <= onset_th] = 0

    m_before, _ = compute_metrics_with_note_no_infer(
        pred_bin, tar_IPT, pred_onset_bin, tar_onset
    )
    m_after, _ = compute_metrics_with_note(
        pred_bin, tar_IPT, pred_onset_bin, tar_onset
    )

    onset_row = tar_onset[0:1, :]
    per_class_note_after = []
    per_class_frame_after = []
    for c in range(NUM_LABELS):
        mc, _ = compute_metrics_with_note(
            pred_bin[c : c + 1],
            tar_IPT[c : c + 1],
            pred_onset_bin,
            onset_row,
        )
        per_class_note_after.append(float(mc["metric/note/f1"][0]))
        per_class_frame_after.append(float(mc["metric/IPT_frame/f1"][0]))

    macro_note_f1 = float(np.mean(per_class_note_after))

    def _pack(m):
        return {
            "note_f1": float(m["metric/note/f1"][0]),
            "note_precision": float(m["metric/note/precision"][0]),
            "note_recall": float(m["metric/note/recall"][0]),
            "frame_f1": float(m["metric/IPT_frame/f1"][0]),
            "frame_precision": float(m["metric/IPT_frame/precision"][0]),
            "frame_recall": float(m["metric/IPT_frame/recall"][0]),
        }

    return {
        "before": _pack(m_before),
        "after": _pack(m_after),
        "macro_note_f1": macro_note_f1,
        "per_class_note_f1_after": per_class_note_after,
        "per_class_frame_f1_after": per_class_frame_after,
    }


def run_full_validation_metrics(
    pred_ipt_chunks: Sequence[np.ndarray],
    tar_ipt_chunks: Sequence[np.ndarray],
    pred_onset_chunks: Sequence[np.ndarray],
    tar_onset_chunks: Sequence[np.ndarray],
    *,
    do_threshold_sweep: bool = True,
    onset_tolerance: float = 0.05,
    event_gap_seconds: float = 1.0,
    default_onset_th: float = 0.5,
    default_frame_th: float = 0.5,
    sweep_focus_classes: Optional[Sequence[int]] = None,
    pred_pitch_chunks: Optional[Sequence[np.ndarray]] = None,
    tremolo_onset_suppress: bool = False,
    tremolo_onset_suppress_pitch_th: float = 0.5,
    tremolo_onset_suppress_align_lookback: int = 0,
) -> Dict:
    """IPT table metrics + threshold sweep + before/after note metrics."""
    if tremolo_onset_suppress and pred_pitch_chunks is None:
        print(
            "Warning: tremolo_onset_suppress enabled but no pitch predictions provided; "
            "suppression skipped."
        )
        tremolo_onset_suppress = False

    sweep = None
    onset_th_pc = None
    frame_th_pc = None
    if do_threshold_sweep:
        sweep = sweep_thresholds_per_class(
            pred_ipt_chunks,
            tar_ipt_chunks,
            pred_onset_chunks,
            tar_onset_chunks,
            onset_tolerance=onset_tolerance,
            event_gap_seconds=event_gap_seconds,
            focus_classes=sweep_focus_classes,
            pred_pitch_chunks=pred_pitch_chunks,
            tremolo_onset_suppress=tremolo_onset_suppress,
            tremolo_onset_suppress_pitch_th=tremolo_onset_suppress_pitch_th,
                tremolo_onset_suppress_align_lookback=tremolo_onset_suppress_align_lookback,
        )
        onset_th_pc = sweep["onset_th_per_class"]
        frame_th_pc = sweep["frame_th_per_class"]

    ipt_default = evaluate_ipt_chunks(
        pred_ipt_chunks,
        tar_ipt_chunks,
        pred_onset_chunks,
        tar_onset_chunks,
        onset_th=default_onset_th,
        frame_th=default_frame_th,
        onset_tolerance=onset_tolerance,
        event_gap_seconds=event_gap_seconds,
        return_chunk_event_f1=True,
        pred_pitch_chunks=pred_pitch_chunks,
        tremolo_onset_suppress=tremolo_onset_suppress,
        tremolo_onset_suppress_pitch_th=tremolo_onset_suppress_pitch_th,
                tremolo_onset_suppress_align_lookback=tremolo_onset_suppress_align_lookback,
    )
    ipt_tuned = evaluate_ipt_chunks(
        pred_ipt_chunks,
        tar_ipt_chunks,
        pred_onset_chunks,
        tar_onset_chunks,
        onset_th=default_onset_th,
        frame_th=default_frame_th,
        onset_th_per_class=onset_th_pc,
        frame_th_per_class=frame_th_pc,
        onset_tolerance=onset_tolerance,
        event_gap_seconds=event_gap_seconds,
        pred_pitch_chunks=pred_pitch_chunks,
        tremolo_onset_suppress=tremolo_onset_suppress,
        tremolo_onset_suppress_pitch_th=tremolo_onset_suppress_pitch_th,
                tremolo_onset_suppress_align_lookback=tremolo_onset_suppress_align_lookback,
    ) if sweep is not None else ipt_default

    prepost = evaluate_note_prepost(
        pred_ipt_chunks,
        tar_ipt_chunks,
        pred_onset_chunks,
        tar_onset_chunks,
        onset_th=default_onset_th,
        frame_th=default_frame_th,
    )

    onset_metrics = evaluate_onset_chunks(
        pred_onset_chunks,
        tar_onset_chunks,
        onset_th=default_onset_th,
        peak_tolerance_seconds=onset_tolerance,
    )

    return {
        "ipt_default_thresholds": ipt_default,
        "ipt_swept_thresholds": ipt_tuned,
        "threshold_sweep": sweep,
        "prepost": prepost,
        "onset": onset_metrics,
    }


def _pn_class_metrics_from_chunks(
    pred_ipt_chunks: Sequence[np.ndarray],
    tar_ipt_chunks: Sequence[np.ndarray],
    pred_onset_chunks: Sequence[np.ndarray],
    tar_onset_chunks: Sequence[np.ndarray],
    *,
    pn_idx: int,
    onset_th: float,
    frame_th: float,
    onset_th_per_class: Optional[Sequence[float]] = None,
    frame_th_per_class: Optional[Sequence[float]] = None,
    onset_tolerance: float = 0.05,
    event_gap_seconds: float = 1.0,
    pred_pitch_chunks: Optional[Sequence[np.ndarray]] = None,
    tremolo_onset_suppress: bool = False,
    tremolo_onset_suppress_pitch_th: float = 0.5,
    tremolo_onset_suppress_align_lookback: int = 0,
) -> Dict[str, float]:
    """PN-only frame/event F1 from a full IPT prediction tensor."""
    metrics = evaluate_ipt_chunks(
        pred_ipt_chunks,
        tar_ipt_chunks,
        pred_onset_chunks,
        tar_onset_chunks,
        onset_th=onset_th,
        frame_th=frame_th,
        onset_th_per_class=onset_th_per_class,
        frame_th_per_class=frame_th_per_class,
        onset_tolerance=onset_tolerance,
        event_gap_seconds=event_gap_seconds,
        pred_pitch_chunks=pred_pitch_chunks,
        tremolo_onset_suppress=tremolo_onset_suppress,
        tremolo_onset_suppress_pitch_th=tremolo_onset_suppress_pitch_th,
                tremolo_onset_suppress_align_lookback=tremolo_onset_suppress_align_lookback,
    )
    return {
        "frame_f1": float(metrics["frame"]["per_class_f1"][pn_idx]),
        "event_f1": float(metrics["event"]["per_class_f1"][pn_idx]),
    }


def run_pn_head_comparison_metrics(
    pred_fused_chunks: Sequence[np.ndarray],
    pred_pn_head_chunks: Sequence[np.ndarray],
    pred_ipt_pn_chunks: Sequence[np.ndarray],
    tar_ipt_chunks: Sequence[np.ndarray],
    pred_onset_chunks: Sequence[np.ndarray],
    tar_onset_chunks: Sequence[np.ndarray],
    *,
    fusion_alpha: float,
    onset_tolerance: float = 0.05,
    event_gap_seconds: float = 1.0,
    default_onset_th: float = 0.5,
    default_frame_th: float = 0.5,
    onset_th_per_class: Optional[Sequence[float]] = None,
    frame_th_per_class: Optional[Sequence[float]] = None,
    pred_pitch_chunks: Optional[Sequence[np.ndarray]] = None,
    tremolo_onset_suppress: bool = False,
    tremolo_onset_suppress_pitch_th: float = 0.5,
    tremolo_onset_suppress_align_lookback: int = 0,
) -> Dict:
    """
    Compare PN class metrics: fused output vs PN-head-only vs IPT-backbone PN channel.
    """
    pn_idx = IPT_NAMES.index("PN")
    eval_kwargs = dict(
        onset_tolerance=onset_tolerance,
        event_gap_seconds=event_gap_seconds,
        pred_pitch_chunks=pred_pitch_chunks,
        tremolo_onset_suppress=tremolo_onset_suppress,
        tremolo_onset_suppress_pitch_th=tremolo_onset_suppress_pitch_th,
                tremolo_onset_suppress_align_lookback=tremolo_onset_suppress_align_lookback,
    )

    default = {
        "fused": _pn_class_metrics_from_chunks(
            pred_fused_chunks,
            tar_ipt_chunks,
            pred_onset_chunks,
            tar_onset_chunks,
            pn_idx=pn_idx,
            onset_th=default_onset_th,
            frame_th=default_frame_th,
            **eval_kwargs,
        ),
        "pn_head": _pn_class_metrics_from_chunks(
            pred_pn_head_chunks,
            tar_ipt_chunks,
            pred_onset_chunks,
            tar_onset_chunks,
            pn_idx=pn_idx,
            onset_th=default_onset_th,
            frame_th=default_frame_th,
            **eval_kwargs,
        ),
        "ipt_pn": _pn_class_metrics_from_chunks(
            pred_ipt_pn_chunks,
            tar_ipt_chunks,
            pred_onset_chunks,
            tar_onset_chunks,
            pn_idx=pn_idx,
            onset_th=default_onset_th,
            frame_th=default_frame_th,
            **eval_kwargs,
        ),
    }

    swept = None
    if onset_th_per_class is not None and frame_th_per_class is not None:
        swept = {
            "fused": _pn_class_metrics_from_chunks(
                pred_fused_chunks,
                tar_ipt_chunks,
                pred_onset_chunks,
                tar_onset_chunks,
                pn_idx=pn_idx,
                onset_th=default_onset_th,
                frame_th=default_frame_th,
                onset_th_per_class=onset_th_per_class,
                frame_th_per_class=frame_th_per_class,
                **eval_kwargs,
            ),
            "pn_head": _pn_class_metrics_from_chunks(
                pred_pn_head_chunks,
                tar_ipt_chunks,
                pred_onset_chunks,
                tar_onset_chunks,
                pn_idx=pn_idx,
                onset_th=default_onset_th,
                frame_th=default_frame_th,
                onset_th_per_class=onset_th_per_class,
                frame_th_per_class=frame_th_per_class,
                **eval_kwargs,
            ),
            "ipt_pn": _pn_class_metrics_from_chunks(
                pred_ipt_pn_chunks,
                tar_ipt_chunks,
                pred_onset_chunks,
                tar_onset_chunks,
                pn_idx=pn_idx,
                onset_th=default_onset_th,
                frame_th=default_frame_th,
                onset_th_per_class=onset_th_per_class,
                frame_th_per_class=frame_th_per_class,
                **eval_kwargs,
            ),
        }

    return {
        "fusion_alpha": float(fusion_alpha),
        "default": default,
        "swept": swept,
    }


def format_pn_head_comparison_report(comparison: Dict) -> str:
    """Side-by-side PN frame/event F1 for fused vs PN head vs IPT PN."""
    alpha = comparison.get("fusion_alpha", 0.0)
    lines = [
        "=" * 72,
        "PN HEAD vs IPT[PN] comparison (PN class only)",
        "=" * 72,
        f"fusion_alpha: {alpha:.2f}  "
        f"(fused PN = {alpha:.2f}*PN_head + {1.0 - alpha:.2f}*IPT[PN])",
        "-" * 72,
        f"{'source':<14} {'frame F1':>10} {'event F1':>10}",
    ]

    def _row(label: str, block: Dict[str, float]) -> str:
        return f"{label:<14} {block['frame_f1'] * 100:9.1f}% {block['event_f1'] * 100:9.1f}%"

    default = comparison["default"]
    lines.append(_row("fused (out)", default["fused"]))
    lines.append(_row("pn_head", default["pn_head"]))
    lines.append(_row("ipt_pn", default["ipt_pn"]))
    head = default["pn_head"]
    ipt = default["ipt_pn"]
    lines.append("-" * 72)
    lines.append(
        "delta (pn_head - ipt_pn):  "
        f"frame {(head['frame_f1'] - ipt['frame_f1']) * 100:+5.1f}pp  "
        f"event {(head['event_f1'] - ipt['event_f1']) * 100:+5.1f}pp"
    )

    swept = comparison.get("swept")
    if swept is not None:
        lines.extend(
            [
                "-" * 72,
                "@ swept per-class thresholds (PN uses sweep optimum)",
            ]
        )
        lines.append(_row("fused (out)", swept["fused"]))
        lines.append(_row("pn_head", swept["pn_head"]))
        lines.append(_row("ipt_pn", swept["ipt_pn"]))
        sh = swept["pn_head"]
        si = swept["ipt_pn"]
        lines.append("-" * 72)
        lines.append(
            "delta (pn_head - ipt_pn):  "
            f"frame {(sh['frame_f1'] - si['frame_f1']) * 100:+5.1f}pp  "
            f"event {(sh['event_f1'] - si['event_f1']) * 100:+5.1f}pp"
        )

    lines.append("=" * 72)
    return "\n".join(lines)


def pn_comparison_to_json_serializable(comparison: Dict) -> Dict:
    out = {
        "fusion_alpha": float(comparison["fusion_alpha"]),
        "default": comparison["default"],
    }
    if comparison.get("swept") is not None:
        out["swept"] = comparison["swept"]
    return out


def format_prepost_report(prepost: Dict) -> str:
    """Before / after onset post-processing (mir_eval note + frame)."""
    lines = [
        "-" * 72,
        "NOTE METRICS — before post-processing (no onset inference)",
        "-" * 72,
    ]
    b = prepost["before"]
    lines.append(
        f"  note F1: {b['note_f1'] * 100:5.1f}%   frame F1: {b['frame_f1'] * 100:5.1f}%"
    )
    lines.append(
        f"  note P/R: {b['note_precision'] * 100:.1f}% / {b['note_recall'] * 100:.1f}%"
    )
    lines.extend(
        [
            "-" * 72,
            "NOTE METRICS — after post-processing (shared onset + IPT)",
            "-" * 72,
        ]
    )
    a = prepost["after"]
    lines.append(
        f"  note F1: {a['note_f1'] * 100:5.1f}%   frame F1: {a['frame_f1'] * 100:5.1f}%"
    )
    lines.append(
        f"  note P/R: {a['note_precision'] * 100:.1f}% / {a['note_recall'] * 100:.1f}%"
    )
    lines.append(f"  macro_note_f1 (mean per-class note F1): {prepost['macro_note_f1'] * 100:.1f}%")
    lines.append(f"{'class':<12} {'note F1':>10} {'frame F1':>10}")
    for name, nf, ff in zip(
        IPT_NAMES,
        prepost["per_class_note_f1_after"],
        prepost["per_class_frame_f1_after"],
    ):
        lines.append(f"{name:<12} {nf * 100:9.1f}% {ff * 100:9.1f}%")
    return "\n".join(lines)


def format_onset_report(onset: Dict, title: str = "ONSET metrics (shared onset head)") -> str:
    """Human-readable onset frame + peak block."""
    fr = onset["frame"]
    pk = onset["peak"]
    lines = [
        "=" * 72,
        title,
        "=" * 72,
        f"threshold: onset_th={onset['threshold']:.2f}  "
        f"peak_tolerance={onset['peak_tolerance_seconds']:.3f}s "
        f"({onset['peak_tolerance_frames']} frames)",
        "-" * 72,
        f"FRAME  onset activation   P: {fr['precision'] * 100:5.1f}%  "
        f"R: {fr['recall'] * 100:5.1f}%  F1: {fr['f1'] * 100:5.1f}%  "
        f"(tp={fr['tp']} fp={fr['fp']} fn={fr['fn']})",
        f"PEAK   onset rising-edge  P: {pk['precision'] * 100:5.1f}%  "
        f"R: {pk['recall'] * 100:5.1f}%  F1: {pk['f1'] * 100:5.1f}%  "
        f"(tp={pk['tp']} fp={pk['fp']} fn={pk['fn']})",
        f"       peaks pred/ref: {onset['n_pred_peaks']} / {onset['n_tar_peaks']}",
        "=" * 72,
    ]
    return "\n".join(lines)


def format_threshold_sweep_report(sweep: Optional[Dict]) -> str:
    if sweep is None:
        return ""
    lines = ["-" * 72, "THRESHOLD SWEEP (per-class best event F1)", "-" * 72]
    lines.append(f"grid: {sweep.get('grid')}")
    for c, name in enumerate(IPT_NAMES):
        lines.append(
            f"  {name:<12} onset_th={sweep['onset_th_per_class'][c]:.1f}  "
            f"frame_th={sweep['frame_th_per_class'][c]:.1f}  "
            f"event_f1={sweep['event_f1_per_class'][c] * 100:.1f}%"
        )
    return "\n".join(lines)


def format_full_evaluation_report(
    bundle: Dict,
    epoch: Optional[int] = None,
) -> str:
    """Table-1 IPT metrics (default + swept) + pre/post note block."""
    parts = []
    title_suffix = f" (epoch {epoch})" if epoch is not None else ""
    parts.append(
        format_ipt_metrics_report(
            bundle["ipt_default_thresholds"],
            title=f"IPT metrics @ default thresholds{title_suffix}",
        )
    )
    if bundle.get("onset") is not None:
        parts.append(
            format_onset_report(
                bundle["onset"],
                title=f"ONSET metrics @ default threshold{title_suffix}",
            )
        )
    if bundle.get("ipt_swept_thresholds") is not bundle.get("ipt_default_thresholds"):
        parts.append(
            format_ipt_metrics_report(
                bundle["ipt_swept_thresholds"],
                title=f"IPT metrics @ swept per-class thresholds{title_suffix}",
            )
        )
    parts.append(format_threshold_sweep_report(bundle.get("threshold_sweep")))
    if bundle.get("pn_comparison") is not None:
        parts.append(format_pn_head_comparison_report(bundle["pn_comparison"]))
    parts.append(format_prepost_report(bundle["prepost"]))
    return "\n\n".join(p for p in parts if p)


def format_ipt_metrics_report(
    metrics: Dict,
    epoch: Optional[int] = None,
    title: Optional[str] = None,
) -> str:
    """Human-readable table for logging."""
    lines: List[str] = []
    if title is None:
        title = "IPT validation metrics"
        if epoch is not None:
            title += f" (epoch {epoch})"
    lines.append("=" * 72)
    lines.append(title)
    lines.append("=" * 72)

    fr = metrics["frame"]
    ev = metrics["event"]
    lines.append(
        f"FRAME  [overall]  MI-F1: {fr['micro_f1'] * 100:5.1f}%   MA-F1: {fr['macro_f1'] * 100:5.1f}%"
    )
    lines.append(
        f"EVENT  [overall]  MI-F1: {ev['micro_f1'] * 100:5.1f}%   MA-F1: {ev['macro_f1'] * 100:5.1f}%"
    )
    lines.append("-" * 72)
    lines.append(f"{'class':<12} {'frame F1':>10} {'event F1':>10}")
    for name, f_fr, f_ev in zip(IPT_NAMES, fr["per_class_f1"], ev["per_class_f1"]):
        lines.append(f"{name:<12} {f_fr * 100:9.1f}% {f_ev * 100:9.1f}%")
    lines.append("=" * 72)
    return "\n".join(lines)


def metrics_to_json_serializable(metrics: Dict) -> Dict:
    """Convert single IPT metrics dict for json.dump."""
    out = {
        "frame": {
            "micro_f1": float(metrics["frame"]["micro_f1"]),
            "macro_f1": float(metrics["frame"]["macro_f1"]),
            "per_class_f1": {
                IPT_NAMES[i]: float(metrics["frame"]["per_class_f1"][i])
                for i in range(NUM_LABELS)
            },
        },
        "event": {
            "micro_f1": float(metrics["event"]["micro_f1"]),
            "macro_f1": float(metrics["event"]["macro_f1"]),
            "per_class_f1": {
                IPT_NAMES[i]: float(metrics["event"]["per_class_f1"][i])
                for i in range(NUM_LABELS)
            },
        },
        "thresholds": metrics.get("thresholds", {}),
        "n_chunks": int(metrics.get("n_chunks", 0)),
    }
    return out


def onset_to_json_serializable(onset: Dict) -> Dict:
    return {
        "frame": {k: float(v) if k in ("precision", "recall", "f1") else int(v)
                  for k, v in onset["frame"].items()},
        "peak": {k: float(v) if k in ("precision", "recall", "f1") else int(v)
                 for k, v in onset["peak"].items()},
        "threshold": float(onset["threshold"]),
        "tar_threshold": float(onset["tar_threshold"]),
        "peak_tolerance_seconds": float(onset["peak_tolerance_seconds"]),
        "peak_tolerance_frames": int(onset["peak_tolerance_frames"]),
        "n_chunks": int(onset["n_chunks"]),
        "n_pred_peaks": int(onset["n_pred_peaks"]),
        "n_tar_peaks": int(onset["n_tar_peaks"]),
    }


def bundle_to_json_serializable(bundle: Dict) -> Dict:
    """Full validation / test bundle for json logging."""
    out = {
        "ipt_default": metrics_to_json_serializable(bundle["ipt_default_thresholds"]),
        "prepost": bundle["prepost"],
    }
    if bundle.get("onset") is not None:
        out["onset"] = onset_to_json_serializable(bundle["onset"])
    if bundle.get("ipt_swept_thresholds") is not None:
        out["ipt_swept"] = metrics_to_json_serializable(bundle["ipt_swept_thresholds"])
    if bundle.get("threshold_sweep") is not None:
        out["threshold_sweep"] = bundle["threshold_sweep"]
    if bundle.get("pn_comparison") is not None:
        out["pn_comparison"] = pn_comparison_to_json_serializable(bundle["pn_comparison"])
    return out


def format_ipt_test_report(
    bundle: Dict,
    *,
    model_name: str,
    checkpoint_path: str,
    test_time: str,
    dataset: str,
    test_group: str,
) -> str:
    """Full text report for offline test scripts (metadata + all metric blocks)."""
    n_chunks = bundle.get("ipt_default_thresholds", {}).get("n_chunks", 0)
    th = bundle.get("ipt_default_thresholds", {}).get("thresholds", {})
    tremolo_sup = th.get("tremolo_onset_suppress", False)
    tremolo_pitch_th = th.get("tremolo_onset_suppress_pitch_th", 0.5)
    tremolo_align = th.get("tremolo_onset_suppress_align_lookback", 0)
    header = [
        f"model_name      : {model_name}",
        f"checkpoint      : {checkpoint_path}",
        f"test_time       : {test_time}",
        f"dataset         : {dataset}",
        f"test_split      : {test_group}",
        f"n_chunks        : {n_chunks}",
        f"tremolo_onset_suppress : {tremolo_sup} (pitch_th={tremolo_pitch_th}, align_lookback={tremolo_align})",
        "",
    ]
    body = format_full_evaluation_report(bundle)
    return "\n".join(header) + body + "\n"


def append_metrics_jsonl(path: str, epoch: int, bundle: Dict, extra: Optional[Dict] = None) -> None:
    rec = {"epoch": epoch, **bundle_to_json_serializable(bundle)}
    if extra:
        rec.update(extra)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
