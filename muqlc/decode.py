"""MuQ-LC event decoding (Eq. 17-20) and validation tuning of its parameters.

Candidates: peaks of the window-averaged onset probability r_bar above theta, then
temporal NMS. For each candidate tau and class c:
  A+ = max p_{t,c} over time(t) in [tau + d+, tau + d+ + 0.16]
  A- = max p_{t,c} over time(t) in [tau + d- - 0.16, tau + d-)
accept (tau, c) if A+ >= eta_c and A+ - 0.5 * A- >= 0.08.
ASSUMPTIONS (appendix summary, unverified): theta grid 0.15..0.85 step 0.1,
NMS in {80, 160} ms, d+ in {0, 40, 80} ms, d- in {0, 20, 40, 60} ms,
eta_c grid 0.05..0.95 step 0.025 (ties -> closer to 0.5, then higher),
empty post window -> nearest frame within 60 ms else skip, empty pre window -> 0.
"""
from __future__ import annotations

import itertools
import os

import numpy as np

from common import CLASS_NAMES, FPS, NUM_CLASSES, event_f1

THETAS = [round(0.15 + 0.1 * i, 2) for i in range(8)]
NMS_MS = [80, 160]
DPLUS_MS = [0, 40, 80]
DMINUS_MS = [0, 20, 40, 60]
ETAS = [round(0.05 + 0.025 * i, 3) for i in range(37)]
WIN = 0.16
MARGIN = 0.08
# NMS boundary. The paper only says "80-ms NMS". ge (default since 2026-12-24): peaks >= 80 ms apart are both kept.
# gt: the gap must exceed 80 ms, i.e. >= 3 frames = 120 ms at 25 Hz; this removed dense glissando onsets
# (RESULTS 4.17). Runs made before 4.17 used gt: set MUQLC_NMS=gt to re-evaluate them.
NMS_RULE = os.environ.get("MUQLC_NMS", "ge")
assert NMS_RULE in ("ge", "gt"), NMS_RULE


def tframe(t):
    return (np.asarray(t) + 0.5) / FPS


def candidates(r: np.ndarray, theta: float, nms_s: float) -> np.ndarray:
    """Peak picking + NMS on onset probability r [T]. Returns candidate times (s)."""
    T = len(r)
    if T == 0:
        return np.zeros(0)
    left = np.r_[-np.inf, r[:-1]]; right = np.r_[r[1:], -np.inf]
    pk = np.where((r >= theta) & (r >= left) & (r > right))[0]
    order = pk[np.argsort(-r[pk], kind="stable")]
    keep = []
    gap = round(nms_s * FPS) + (NMS_RULE == "gt")  # minimum kept distance in frames
    for t in order:
        if all(abs(t - k) >= gap for k in keep):
            keep.append(t)
    return np.sort(tframe(np.array(keep, dtype=np.int64)))


def class_scores(p: np.ndarray, taus: np.ndarray, dplus: float, dminus: float):
    """A+ and A- for each candidate: arrays [n_cand, C] (A+ NaN = skip)."""
    T = p.shape[0]
    times = tframe(np.arange(T))
    ap = np.full((len(taus), NUM_CLASSES), np.nan); am = np.zeros((len(taus), NUM_CLASSES))
    for i, tau in enumerate(taus):
        lo, hi = tau + dplus, tau + dplus + WIN
        idx = np.where((times >= lo - 1e-9) & (times <= hi + 1e-9))[0]
        if len(idx) == 0:
            near = np.argmin(np.abs(times - np.clip(times, lo, hi)))
            d = abs(times[near] - np.clip(times[near], lo, hi))
            if d <= 0.06:
                idx = np.array([near])
        if len(idx):
            ap[i] = p[idx].max(0)
        lo2, hi2 = tau + dminus - WIN, tau + dminus
        idx2 = np.where((times >= lo2 - 1e-9) & (times < hi2 - 1e-9))[0]
        if len(idx2):
            am[i] = p[idx2].max(0)
    return ap, am


def accept(taus, ap, am, eta) -> list[tuple[float, int]]:
    out = []
    for c in range(NUM_CLASSES):
        ok = (~np.isnan(ap[:, c])) & (np.nan_to_num(ap[:, c], nan=-1) >= eta[c]) & \
             (np.nan_to_num(ap[:, c], nan=-1) - 0.5 * am[:, c] >= MARGIN)
        last = -1.0
        for t in taus[ok]:
            if t - last > 1e-3:  # merge same-class duplicates within 1 ms
                out.append((float(t), c)); last = t
    return out


def decode(r_list, p_list, params) -> list[list[tuple[float, int]]]:
    outs = []
    for r, p in zip(r_list, p_list):
        taus = candidates(r, params["theta"], params["nms_ms"] / 1000)
        ap, am = class_scores(p, taus, params["dplus_ms"] / 1000, params["dminus_ms"] / 1000)
        outs.append(accept(taus, ap, am, params["eta"]))
    return outs


def _tie_key(eta, f):
    return (round(f, 10), -abs(eta - 0.5), eta)


def tune(r_list, p_list, refs, log=print) -> dict:
    """Grid over (theta, NMS, d+, d-); eta_c chosen per class (classes decode independently).
    Selection: validation event macro F1."""
    best = None
    for theta, nms, dp, dm in itertools.product(THETAS, NMS_MS, DPLUS_MS, DMINUS_MS):
        pre = []
        for r, p in zip(r_list, p_list):
            taus = candidates(r, theta, nms / 1000)
            ap, am = class_scores(p, taus, dp / 1000, dm / 1000)
            pre.append((taus, ap, am))
        eta_best = [0.5] * NUM_CLASSES; f_best = [-1.0] * NUM_CLASSES
        for eta in ETAS:
            ests = [accept(t, ap, am, [eta] * NUM_CLASSES) for t, ap, am in pre]
            pc = event_f1(refs, ests)["per_class_f1"]
            for c, name in enumerate(CLASS_NAMES):
                if _tie_key(eta, pc[name]) > _tie_key(eta_best[c], f_best[c]):
                    eta_best[c], f_best[c] = eta, pc[name]
        macro = float(np.mean(f_best))
        if best is None or macro > best["val_macro_f1"]:
            best = {"theta": theta, "nms_ms": nms, "dplus_ms": dp, "dminus_ms": dm,
                    "eta": eta_best, "val_macro_f1": macro}
            log(f"  tune: theta {theta} nms {nms} d+ {dp} d- {dm} -> val event MA {100*macro:.2f}")
    return best


DEFAULT = {"theta": 0.5, "nms_ms": 80, "dplus_ms": 0, "dminus_ms": 0, "eta": [0.5] * NUM_CLASSES}
