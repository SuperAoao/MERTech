#!/usr/bin/env python3
"""Generate AAAI Fig.1 (schematic) and Fig.2 (before/after case study) for TSOS.

Outputs (PDF + PNG) under docs/aaai/figures/:
  fig1_tsos_schematic.{pdf,png}
  fig2_tsos_case_study.{pdf,png}

Usage:
  conda activate guzheng
  python docs/aaai/figures/make_tsos_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.lines import Line2D

OUT_DIR = Path(__file__).resolve().parent
FEATURE_RATE = 75.0  # Hz, MERTech Guzheng feature rate


# ---------------------------------------------------------------------------
# Minimal copy of suppress logic (keeps figure script self-contained)
# ---------------------------------------------------------------------------
def onset_peak_indices(onset_bin: np.ndarray) -> np.ndarray:
    m = onset_bin.astype(bool)
    if m.size == 0:
        return np.zeros((0,), dtype=np.int64)
    rising = np.zeros(m.shape[0], dtype=bool)
    rising[0] = m[0]
    if m.shape[0] > 1:
        rising[1:] = m[1:] & ~m[:-1]
    return np.flatnonzero(rising).astype(np.int64)


def dominant_pitch_bin(pitch_prob: np.ndarray, frame_idx: int, pitch_th: float):
    col = pitch_prob[:, frame_idx]
    bin_idx = int(col.argmax())
    if float(col[bin_idx]) <= pitch_th:
        return None
    return bin_idx


def suppress_tremolo_onsets_same_pitch(
    onset_prob, tremolo_prob, pitch_prob, onset_th, tremolo_th, pitch_th=0.5
):
    out = np.asarray(onset_prob, dtype=np.float32).copy().reshape(-1)
    tr = np.asarray(tremolo_prob, dtype=np.float32).reshape(-1)
    pitch = np.asarray(pitch_prob, dtype=np.float32)
    t_len = min(out.shape[0], tr.shape[0], pitch.shape[1])
    out = out[:t_len].copy()
    tr = tr[:t_len]
    pitch = pitch[:, :t_len]
    peaks = onset_peak_indices((out > onset_th).astype(np.uint8))
    in_event = False
    event_pitch = None
    last_pos = 0
    suppressed = []
    kept = []
    for peak in peaks:
        p = int(peak)
        if last_pos < p:
            gap_seg = tr[last_pos:p]
            if gap_seg.size > 0 and np.any(gap_seg <= tremolo_th):
                in_event = False
                event_pitch = None
        if tr[p] <= tremolo_th:
            last_pos = p + 1
            continue
        pitch_p = dominant_pitch_bin(pitch, p, pitch_th)
        do_suppress = (
            in_event
            and pitch_p is not None
            and event_pitch is not None
            and pitch_p == event_pitch
        )
        if do_suppress:
            out[p] = 0.0
            suppressed.append(p)
        else:
            in_event = True
            event_pitch = pitch_p
            kept.append(p)
        last_pos = p + 1
    return out, np.asarray(kept, dtype=np.int64), np.asarray(suppressed, dtype=np.int64)


def events_from_onset_and_frame(onset, tremolo, onset_th=0.5, frame_th=0.5):
    """Rising-edge events on tremolo channel (extract_notes-style extent)."""
    o = (np.asarray(onset).reshape(-1) > onset_th).astype(np.uint8)
    f = (np.asarray(tremolo).reshape(-1) > frame_th).astype(np.uint8)
    peaks = onset_peak_indices(o)
    intervals = []
    for p in peaks:
        if f[p] == 0:
            continue
        onset_i = int(p)
        offset = onset_i
        while offset < len(o) and (o[offset] or f[offset]):
            offset += 1
            if offset >= len(o):
                break
        if offset > onset_i:
            intervals.append((onset_i / FEATURE_RATE, offset / FEATURE_RATE))
    return intervals


def events_segmented_by_peaks(onset, tremolo, onset_th=0.5, frame_th=0.5):
    """Display helper: each tremolo onset peak opens an event until the next peak.

    Communicates over-segmentation clearly (matches Fig.1 narrative). Real
    extract_notes would extend each event to tremolo offset; mir_eval then sees
    many overlapping FPs — same failure mode.
    """
    o = (np.asarray(onset).reshape(-1) > onset_th).astype(np.uint8)
    f = (np.asarray(tremolo).reshape(-1) > frame_th).astype(np.uint8)
    peaks = [int(p) for p in onset_peak_indices(o) if f[p] == 1]
    if not peaks:
        return []
    # tremolo region end
    active = np.flatnonzero(f)
    trem_end = (int(active[-1]) + 1) / FEATURE_RATE if active.size else peaks[-1] / FEATURE_RATE
    intervals = []
    for i, p in enumerate(peaks):
        a = p / FEATURE_RATE
        if i + 1 < len(peaks):
            b = peaks[i + 1] / FEATURE_RATE
        else:
            b = trem_end
        if b > a:
            intervals.append((a, b))
    return intervals


def _setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig, stem: str):
    for ext in ("pdf", "png"):
        path = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"wrote {path}")


# ---------------------------------------------------------------------------
# Fig.1 — Schematic
# ---------------------------------------------------------------------------
def make_fig1():
    _setup_style()
    fig, axes = plt.subplots(
        2, 1, figsize=(7.2, 3.6), sharex=True, gridspec_kw={"hspace": 0.35}
    )

    # Synthetic timeline in seconds
    t0, t1 = 0.0, 2.4
    trem_start, trem_end = 0.35, 2.05
    peak_times = np.array([0.40, 0.70, 1.00, 1.30, 1.60, 1.90])
    # One different-pitch peak after a gap (kept) — not shown to keep fig simple

    def draw_panel(ax, title, kept_peaks, suppressed_peaks, event_intervals, ylabel_events):
        # Tremolo activation band
        ax.axhspan(0.55, 0.85, xmin=0, xmax=1, color="white")  # noop placeholder
        ax.fill_between(
            [trem_start, trem_end],
            0.62,
            0.78,
            color="#4C78A8",
            alpha=0.25,
            label="Tremolo activation",
            zorder=1,
        )
        ax.plot(
            [trem_start, trem_end],
            [0.70, 0.70],
            color="#4C78A8",
            lw=2.0,
            solid_capstyle="butt",
            zorder=2,
        )

        # Onset markers
        for tt in kept_peaks:
            ax.plot(tt, 0.70, marker="^", markersize=9, color="#333333", zorder=4)
        for tt in suppressed_peaks:
            ax.plot(tt, 0.70, marker="x", markersize=9, color="#E45756", mew=2.0, zorder=5)

        # Event bars
        y_ev = 0.28
        for i, (a, b) in enumerate(event_intervals):
            ax.barh(
                y_ev,
                b - a,
                left=a,
                height=0.18,
                color="#F58518",
                edgecolor="#9C5400",
                linewidth=0.6,
                alpha=0.9,
                zorder=3,
            )
            ax.text(
                (a + b) / 2,
                y_ev,
                f"e{i+1}",
                ha="center",
                va="center",
                fontsize=7,
                color="white",
                fontweight="bold",
                zorder=4,
            )

        ax.set_xlim(t0, t1)
        ax.set_ylim(0.05, 0.95)
        ax.set_yticks([0.28, 0.70])
        ax.set_yticklabels([ylabel_events, "Onset peaks\n+ tremolo"])
        ax.set_title(title, loc="left", fontweight="bold", pad=4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Without TSOS: every peak starts an event (fragmented)
    without_intervals = [(p, min(p + 0.28, trem_end)) for p in peak_times]
    draw_panel(
        axes[0],
        "(a) Without TSOS: shared onset rising edges over-segment tremolo",
        kept_peaks=peak_times,
        suppressed_peaks=[],
        event_intervals=without_intervals,
        ylabel_events="Decoded\nevents",
    )

    # With TSOS: only first peak kept; one long event
    with_intervals = [(peak_times[0], trem_end)]
    draw_panel(
        axes[1],
        "(b) With TSOS: same-pitch continuation peaks suppressed → one event",
        kept_peaks=peak_times[:1],
        suppressed_peaks=peak_times[1:],
        event_intervals=with_intervals,
        ylabel_events="Decoded\nevents",
    )
    axes[1].set_xlabel("Time (s)")

    legend_elems = [
        mpatches.Patch(facecolor="#4C78A8", alpha=0.25, edgecolor="#4C78A8", label="Tremolo activation"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#333333", markersize=9, label="Kept onset peak"),
        Line2D([0], [0], marker="x", color="#E45756", markersize=9, markeredgewidth=2, label="Suppressed onset peak"),
        mpatches.Patch(facecolor="#F58518", edgecolor="#9C5400", label="Predicted tremolo event"),
    ]
    fig.legend(
        handles=legend_elems,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.subplots_adjust(top=0.86)
    _save(fig, "fig1_tsos_schematic")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig.2 — Case study (constructed to match observed failure mode; real TSOS)
# Pattern inspired by failure_inspection chunk55: dense onsets, continuous
# tremolo frame ≈1, event_f1≈0 without merging.
# ---------------------------------------------------------------------------
def make_fig2():
    _setup_style()
    rng = np.random.RandomState(0)
    T = int(5.0 * FEATURE_RATE)  # 5 s chunk
    t = np.arange(T) / FEATURE_RATE

    # Continuous tremolo region ~0.45–2.15s (matches real failure pattern)
    trem = np.zeros(T, dtype=np.float32)
    i0, i1 = int(0.45 * FEATURE_RATE), int(2.15 * FEATURE_RATE)
    trem[i0:i1] = 0.95
    # soft edges
    trem[i0 : i0 + 3] = np.linspace(0.2, 0.95, 3)
    trem[i1 - 3 : i1] = np.linspace(0.95, 0.2, 3)

    # GT: single tremolo event spanning the region
    gt_interval = (0.48, 2.05)

    # Dense predicted onset peaks inside tremolo (pluck-rate ~3–4 Hz).
    # Use single-frame peaks so zeroing the rising-edge frame fully removes the peak
    # (matches TSOS, which clears the rising-edge index used by extract_notes).
    onset = np.zeros(T, dtype=np.float32)
    peak_frames = []
    for sec in np.arange(0.50, 2.05, 0.28):
        f = int(round(sec * FEATURE_RATE))
        onset[f] = 0.92
        peak_frames.append(f)
    # A few onsets outside tremolo (unaffected by TSOS)
    for sec in (2.6, 3.4, 4.2):
        f = int(round(sec * FEATURE_RATE))
        onset[f] = 0.85
        peak_frames.append(f)

    # Constant dominant pitch inside tremolo; different pitch late
    P = 88
    pitch = np.zeros((P, T), dtype=np.float32)
    pitch[40, :] = 0.1
    pitch[40, i0:i1] = 0.85
    pitch[55, int(2.6 * FEATURE_RATE) :] = 0.8

    onset_th, trem_th, pitch_th = 0.5, 0.5, 0.5
    onset_sup, kept, suppressed = suppress_tremolo_onsets_same_pitch(
        onset, trem, pitch, onset_th, trem_th, pitch_th
    )

    events_before = events_segmented_by_peaks(onset, trem, onset_th, trem_th)
    events_after = events_from_onset_and_frame(onset_sup, trem, onset_th, trem_th)
    # Keep only events overlapping tremolo region for the event lanes clarity
    def in_tremolo_region(iv):
        return iv[0] < 2.2 and iv[1] > 0.4

    events_before = [e for e in events_before if in_tremolo_region(e)]
    events_after = [e for e in events_after if in_tremolo_region(e)]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(7.2, 5.4),
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.1, 0.7, 0.7], "hspace": 0.18},
    )

    # Row 0: onset before
    ax = axes[0]
    ax.plot(t, onset, color="#F58518", lw=1.0, label="Pred. onset")
    for f in peak_frames:
        if i0 <= f < i1:
            ax.plot(f / FEATURE_RATE, onset[f], "o", color="#333333", ms=3.5, zorder=3)
    ax.set_ylabel("Onset")
    ax.set_ylim(-0.05, 1.15)
    ax.set_title(
        "(a) Shared onset peaks during continuous tremolo (high frame F1 failure mode)",
        loc="left",
        fontweight="bold",
    )
    ax.legend(loc="upper right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Row 1: tremolo frame + GT
    ax = axes[1]
    ax.fill_between(
        t,
        0,
        ((t >= gt_interval[0]) & (t <= gt_interval[1])).astype(float),
        color="#4C78A8",
        alpha=0.25,
        label="GT tremolo",
    )
    ax.plot(t, trem, color="#F58518", lw=1.2, label="Pred. tremolo")
    ax.axhline(0.5, color="gray", ls="--", lw=0.7, label="frame thr.")
    ax.set_ylabel("Tremolo")
    ax.set_ylim(-0.05, 1.15)
    ax.set_title(
        "(b) Tremolo frame activation (frame recognition already strong)",
        loc="left",
        fontweight="bold",
    )
    ax.legend(loc="upper right", frameon=False, ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    def draw_events(ax, intervals, title, suppressed_frames=None, kept_frames=None):
        ax.barh(
            0.75,
            gt_interval[1] - gt_interval[0],
            left=gt_interval[0],
            height=0.2,
            color="#4C78A8",
            alpha=0.35,
            edgecolor="#4C78A8",
            label="GT event",
        )
        for i, (a, b) in enumerate(intervals):
            ax.barh(
                0.35,
                b - a,
                left=a,
                height=0.25,
                color="#F58518",
                edgecolor="#9C5400",
                lw=0.5,
                alpha=0.95,
            )
            ax.text(
                (a + b) / 2,
                0.35,
                f"{i+1}",
                ha="center",
                va="center",
                fontsize=7,
                color="white",
                fontweight="bold",
            )
        if suppressed_frames is not None:
            for f in suppressed_frames:
                ax.plot(f / FEATURE_RATE, 0.08, "x", color="#E45756", ms=6, mew=1.5)
        if kept_frames is not None:
            for f in kept_frames:
                if i0 <= f < i1:
                    ax.plot(f / FEATURE_RATE, 0.08, "^", color="#333333", ms=5)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.35, 0.75])
        ax.set_yticklabels(["Pred. events", "GT event"])
        ax.set_title(title, loc="left", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    supp_in = suppressed[(suppressed >= i0) & (suppressed < i1)]
    kept_in = kept[(kept >= i0) & (kept < i1)]

    draw_events(
        axes[2],
        events_before,
        f"(c) Without TSOS: {len(events_before)} fragmented tremolo events",
        suppressed_frames=None,
        kept_frames=None,
    )
    draw_events(
        axes[3],
        events_after,
        f"(d) With TSOS: {len(events_after)} event(s); × = suppressed same-pitch peaks",
        suppressed_frames=supp_in,
        kept_frames=kept_in,
    )
    axes[3].set_xlabel("Time (s)")
    axes[3].set_xlim(0, 5)


    legend_elems = [
        mpatches.Patch(facecolor="#4C78A8", alpha=0.35, edgecolor="#4C78A8", label="GT tremolo event"),
        mpatches.Patch(facecolor="#F58518", edgecolor="#9C5400", label="Predicted tremolo event"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#333333", markersize=7, label="Kept onset"),
        Line2D([0], [0], marker="x", color="#E45756", markersize=7, markeredgewidth=1.5, label="Suppressed onset"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.subplots_adjust(top=0.90)
    _save(fig, "fig2_tsos_case_study")
    plt.close(fig)

    print(
        f"Fig.2 stats: events_before={len(events_before)}, events_after={len(events_after)}, "
        f"suppressed_in_tremolo={len(supp_in)}, kept_in_tremolo={len(kept_in)}"
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()


if __name__ == "__main__":
    main()
