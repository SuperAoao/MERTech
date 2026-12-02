import numpy as np
import torch
from scipy.stats import hmean
from collections import defaultdict

from mir_eval.transcription import precision_recall_f1_overlap as evaluate_notes
from mir_eval.util import midi_to_hz

from config_cbf import FEATURE_RATE
from lib import extract_notes, extract_notes_original


def _f1_from_pr(p: float, r: float, eps: float = 1e-12) -> float:
    return float(hmean([p + eps, r + eps]) - eps)


def frame_prf_per_class(pred_bin: np.ndarray, tar_bin: np.ndarray):
    """
    pred_bin, tar_bin: [C, T] binary {0,1}
    Returns dict with per-class precision/recall/f1 arrays (len C)
    """
    assert pred_bin.shape == tar_bin.shape and pred_bin.ndim == 2
    C, T = pred_bin.shape
    eps = 1e-12
    prec = np.zeros(C, dtype=np.float64)
    rec = np.zeros(C, dtype=np.float64)
    f1 = np.zeros(C, dtype=np.float64)
    for c in range(C):
        p = pred_bin[c]
        t = tar_bin[c]
        tp = float(np.sum((p == 1) & (t == 1)))
        fp = float(np.sum((p == 1) & (t == 0)))
        fn = float(np.sum((p == 0) & (t == 1)))
        pr = tp / (tp + fp + eps)
        rr = tp / (tp + fn + eps)
        prec[c] = pr
        rec[c] = rr
        f1[c] = _f1_from_pr(pr, rr, eps=eps)
    return {"precision": prec, "recall": rec, "f1": f1}


def frame_micro_macro_f1(pred_bin: np.ndarray, tar_bin: np.ndarray):
    """
    pred_bin, tar_bin: [C, T] binary
    Returns: (micro_f1, macro_f1)
    """
    assert pred_bin.shape == tar_bin.shape and pred_bin.ndim == 2
    eps = 1e-12
    tp = float(np.sum((pred_bin == 1) & (tar_bin == 1)))
    fp = float(np.sum((pred_bin == 1) & (tar_bin == 0)))
    fn = float(np.sum((pred_bin == 0) & (tar_bin == 1)))
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    micro = _f1_from_pr(p, r, eps=eps)
    per = frame_prf_per_class(pred_bin, tar_bin)
    macro = float(np.mean(per["f1"]))
    return micro, macro


def _binary_to_intervals(x_1d: np.ndarray):
    """
    x_1d: [T] binary
    Returns intervals as [N,2] frame indices [on, off) with off exclusive.
    """
    assert x_1d.ndim == 1
    x = x_1d.astype(np.int8)
    T = x.shape[0]
    intervals = []
    in_seg = False
    start = 0
    for i in range(T):
        if not in_seg and x[i] == 1:
            in_seg = True
            start = i
        elif in_seg and x[i] == 0:
            intervals.append([start, i])
            in_seg = False
    if in_seg:
        intervals.append([start, T])
    if len(intervals) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(intervals, dtype=np.int64)


def event_prf_per_class(pred_bin: np.ndarray, tar_bin: np.ndarray, onset_tolerance_s: float = 0.05):
    """
    Event-level metrics per class using mir_eval's note matching on intervals only.
    pred_bin, tar_bin: [C, T] binary
    Returns dict with per-class precision/recall/f1 arrays (len C)
    """
    assert pred_bin.shape == tar_bin.shape and pred_bin.ndim == 2
    C, T = pred_bin.shape
    prec = np.zeros(C, dtype=np.float64)
    rec = np.zeros(C, dtype=np.float64)
    f1 = np.zeros(C, dtype=np.float64)
    for c in range(C):
        ref_int = _binary_to_intervals(tar_bin[c])
        est_int = _binary_to_intervals(pred_bin[c])

        # to seconds
        ref = (ref_int / FEATURE_RATE).astype(np.float64)
        est = (est_int / FEATURE_RATE).astype(np.float64)

        # dummy pitches (single class) -- must be positive for mir_eval
        p_ref = np.ones((len(ref),), dtype=np.float64)
        p_est = np.ones((len(est),), dtype=np.float64)

        if len(ref) == 0 and len(est) == 0:
            prec[c] = 0.0
            rec[c] = 0.0
            f1[c] = 0.0
            continue

        p, r, ff, _ = evaluate_notes(
            ref,
            p_ref,
            est,
            p_est,
            offset_ratio=None,
            onset_tolerance=onset_tolerance_s,
            pitch_tolerance=0,
        )
        prec[c] = p
        rec[c] = r
        f1[c] = ff
    return {"precision": prec, "recall": rec, "f1": f1}


def event_micro_macro_f1(pred_bin: np.ndarray, tar_bin: np.ndarray, onset_tolerance_s: float = 0.05):
    """
    Micro-F1 at event level: sum TP/FP/FN across classes using interval matching.
    Macro-F1: mean of per-class event F1.
    """
    assert pred_bin.shape == tar_bin.shape and pred_bin.ndim == 2
    per = event_prf_per_class(pred_bin, tar_bin, onset_tolerance_s=onset_tolerance_s)
    macro = float(np.mean(per["f1"]))

    # micro: accumulate counts by turning pr/rec back to counts via matching with mir_eval:
    # we approximate by summing TP/FP/FN inferred from P/R and n_ref/n_est per class.
    # This avoids re-implementing matching logic.
    tp = 0.0
    fp = 0.0
    fn = 0.0
    for c in range(pred_bin.shape[0]):
        ref_n = len(_binary_to_intervals(tar_bin[c]))
        est_n = len(_binary_to_intervals(pred_bin[c]))
        p = float(per["precision"][c])
        r = float(per["recall"][c])
        # Handle empty cases
        if ref_n == 0 and est_n == 0:
            continue
        # TP from recall
        tp_c = r * ref_n
        fn_c = ref_n - tp_c
        # FP from precision (if est_n>0)
        if est_n > 0:
            tp_from_p = p * est_n
            # choose consistent TP estimate
            tp_c = min(tp_c, tp_from_p)
            fp_c = est_n - tp_c
        else:
            fp_c = 0.0
        tp += tp_c
        fp += fp_c
        fn += fn_c

    eps = 1e-12
    p_micro = tp / (tp + fp + eps)
    r_micro = tp / (tp + fn + eps)
    micro = _f1_from_pr(p_micro, r_micro, eps=eps)
    return micro, macro


def _events_to_mir_eval(pitches: np.ndarray, intervals: np.ndarray):
    if intervals.size == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    iv = (intervals / FEATURE_RATE).reshape(-1, 2).astype(np.float64)
    hz = np.array([midi_to_hz(int(p)) for p in pitches], dtype=np.float64)
    return iv, hz


def _ref_events(tar_onset: np.ndarray, tar_bin: np.ndarray):
    """Reference events: shared GT onset row + per-class GT frames (MERTech protocol)."""
    p, i = extract_notes(
        torch.from_numpy(tar_onset.astype(np.float32)).transpose(-1, -2),
        torch.from_numpy(tar_bin.astype(np.float32)).transpose(-1, -2),
    )
    return _events_to_mir_eval(p, i)


def _est_events_no_onset(pred_bin: np.ndarray):
    """Estimated events for an IPT-only model: each rising edge of an active frame run starts an event."""
    x = torch.from_numpy(pred_bin.astype(np.float32)).transpose(-1, -2)
    p, i = extract_notes_original(x, x)
    return _events_to_mir_eval(p, i)


def _match_f1(ref, est, onset_tolerance: float) -> float:
    (ref_i, ref_p), (est_i, est_p) = ref, est
    if ref_i.shape[0] == 0 and est_i.shape[0] == 0:
        return 0.0
    _, _, f, _ = evaluate_notes(
        ref_i, ref_p, est_i, est_p,
        offset_ratio=None, onset_tolerance=onset_tolerance, pitch_tolerance=0,
    )
    return float(f)


def evaluate_cbf_ipt(
    pred_prob: np.ndarray,
    tar: np.ndarray,
    tar_onset: np.ndarray,
    frame_th: float = 0.5,
    onset_tolerance: float = 0.05,
):
    """
    IPT-only evaluation on a concatenated sequence, following MERTech's
    "before post-processing" protocol (`compute_metrics_with_note_no_infer`).

    pred_prob, tar: [C, T]; tar_onset: [1, T].
    Event micro pools all classes (class index encoded as pitch); event macro averages
    per-class F1 (a class with no reference and no estimate counts as 0).
    """
    assert pred_prob.shape == tar.shape and pred_prob.ndim == 2
    pred_bin = (pred_prob > frame_th).astype(np.int8)
    tar_bin = (tar > 0.5).astype(np.int8)
    onset_row = (tar_onset[:1] > 0.5).astype(np.int8)
    C = pred_bin.shape[0]

    fr_mi, fr_ma = frame_micro_macro_f1(pred_bin, tar_bin)
    fr_per = frame_prf_per_class(pred_bin, tar_bin)["f1"]

    ev_mi = _match_f1(_ref_events(onset_row, tar_bin), _est_events_no_onset(pred_bin), onset_tolerance)
    ev_per = [
        _match_f1(
            _ref_events(onset_row, tar_bin[c : c + 1]),
            _est_events_no_onset(pred_bin[c : c + 1]),
            onset_tolerance,
        )
        for c in range(C)
    ]
    ev_ma = float(np.mean(ev_per))

    legacy_mi, legacy_ma = event_micro_macro_f1(pred_bin, tar_bin, onset_tolerance_s=onset_tolerance)

    return {
        "frame_micro_f1": float(fr_mi),
        "frame_macro_f1": float(fr_ma),
        "event_micro_f1": float(ev_mi),
        "event_macro_f1": ev_ma,
        "frame_per_class_f1": [float(v) for v in fr_per],
        "event_per_class_f1": [float(v) for v in ev_per],
        "legacy_run_event_micro_f1": float(legacy_mi),
        "legacy_run_event_macro_f1": float(legacy_ma),
    }

