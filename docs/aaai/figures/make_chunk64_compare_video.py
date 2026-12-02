#!/usr/bin/env python3
"""One comparison video: Prior (2 rows) | Full OCER (2 rows, framed) | GT.

Layout (top → bottom):
  Mel
  Prior block:    Baseline · GuzPyramidNet
  Full OCER block (emerald frame): Baseline · GuzPyramidNet
  Ground truth

Shared playhead + GT-driven technique highlight. Callout on the short tremolo
where Guz Prior over-segments and OCER merges.

Usage:
  conda activate guzheng
  python docs/aaai/figures/make_chunk64_compare_video.py
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from matplotlib.patches import FancyBboxPatch, Rectangle
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[3]
# load sibling module with decode helpers
_spec = importlib.util.spec_from_file_location(
    "chunk64_panels",
    ROOT / "docs" / "aaai" / "figures" / "make_chunk64_prior_ocer_panels.py",
)
panels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(panels)

from experiment_config import apply_experiment_config, resolve_config_for_run  # noqa: E402
from load_data import load_test_tracks  # noqa: E402
import config as config_mod  # noqa: E402
from metrics_ipt import IPT_NAMES, FEATURE_RATE  # noqa: E402

OUT = panels.OUT
FPS = 30
DPI = 130

# Dark theme — Prior = cold/wrong (red), OCER = correct (emerald)
BG = "#0b0d12"
AX_BG = "#12151c"
PRIOR_HDR = "#3b1518"
PRIOR_EDGE = "#f87171"
PRIOR_AX = "#1a1012"
OCER_HDR = "#0f3d2e"
OCER_EDGE = "#34d399"
OCER_AX = "#0c1f18"
GT_HDR = "#1a2332"
GT_EDGE = "#94a3b8"
PLAYHEAD = "#fbbf24"
HL_PRIMARY = "#fbbf24"
HL_SECOND = "#e2e8f0"
ERR = "#ef4444"
ERR_SOFT = "#fb7185"
OK = "#34d399"
TEXT = "#f1f5f9"
MUTED = "#94a3b8"

TECH_COLORS = panels.TECH_COLORS


def _desat(hex_color, factor=0.45):
    """Blend color toward gray so Prior bars look duller than OCER/GT."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    gray = 0.35 * 255
    r = int(r * factor + gray * (1 - factor))
    g = int(g * factor + gray * (1 - factor))
    b = int(b * factor + gray * (1 - factor))
    return f"#{r:02x}{g:02x}{b:02x}"


def match_fp_fn(est, ref, onset_tol=0.05):
    """Return (fp_intervals, fn_intervals) for one class."""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if ref.size == 0:
        return (est.copy() if est.size else np.zeros((0, 2)), np.zeros((0, 2)))
    if est.size == 0:
        return np.zeros((0, 2)), ref.copy()
    from mir_eval.transcription import match_notes

    pairs = match_notes(
        ref,
        np.full(len(ref), 440.0),
        est,
        np.full(len(est), 440.0),
        onset_tolerance=onset_tol,
        pitch_tolerance=50.0,
        offset_ratio=None,
    )
    me = {e for _, e in pairs}
    mr = {r for r, _ in pairs}
    fp = est[[i for i in range(len(est)) if i not in me]]
    fn = ref[[i for i in range(len(ref)) if i not in mr]]
    return fp, fn


def style_ax(ax, *, facecolor=AX_BG, spine=None):
    ax.set_facecolor(facecolor)
    for sp in ax.spines.values():
        sp.set_color(spine or "#334155")
        sp.set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=11, pad=10)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(MUTED)


def draw_roll(
    ax,
    iv_dict,
    peaks,
    *,
    names,
    tmax,
    focus_span,
    facecolor=AX_BG,
    desaturate=False,
    bar_alpha=0.95,
    spine=None,
):
    style_ax(ax, facecolor=facecolor, spine=spine)
    f0, f1 = focus_span
    ax.set_xlim(0, tmax)
    ax.set_ylim(-0.5, len(names) - 0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(list(names), fontsize=11, color=TEXT)
    ax.tick_params(axis="y", pad=12, length=4)
    ax.axvline(f0, color="#475569", ls="--", lw=0.7, alpha=0.7)
    ax.axvline(f1, color="#475569", ls="--", lw=0.7, alpha=0.7)
    ax.axvspan(f0, f1, color="#22d3ee", alpha=0.04, zorder=0)
    for yi, name in enumerate(names):
        color = TECH_COLORS[name]
        if desaturate:
            color = _desat(color, 0.40)
        iv = np.asarray(iv_dict.get(name, np.zeros((0, 2))))
        for left, right in iv:
            ax.barh(
                yi,
                width=max(right - left, 1e-3),
                left=left,
                height=0.62,
                color=color,
                alpha=bar_alpha,
                edgecolor="#0b0d12",
                linewidth=0.35,
                zorder=3,
            )
        if peaks is not None and name == "tremolo":
            for p in peaks:
                if 0 <= p <= tmax:
                    ax.plot(
                        p,
                        yi,
                        marker="|",
                        color="#fff7ed",
                        markersize=11,
                        markeredgewidth=1.6,
                        zorder=6,
                    )
    ax.grid(axis="x", color="#1e293b", alpha=0.9, lw=0.6)


def overlay_class_errors(ax, est, ref, class_name, names, *, show_fp=True, show_fn=True):
    """Paint FP (solid red outline + ×) and FN (hatched ghost + FN tag)."""
    yi = list(names).index(class_name)
    fp, fn = match_fp_fn(est.get(class_name, np.zeros((0, 2))), ref.get(class_name, np.zeros((0, 2))))
    arts = []
    if show_fp:
        for t0, t1 in fp:
            rect = Rectangle(
                (t0, yi - 0.42),
                max(t1 - t0, 0.04),
                0.84,
                fill=True,
                facecolor=ERR,
                alpha=0.28,
                edgecolor=ERR,
                linewidth=2.2,
                linestyle="-",
                zorder=20,
                clip_on=False,
            )
            ax.add_patch(rect)
            arts.append(rect)
            ax.text(
                0.5 * (t0 + t1),
                yi + 0.52,
                "FP",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=ERR,
                zorder=22,
                clip_on=False,
            )
            ax.plot(
                t0,
                yi,
                marker="x",
                color=ERR,
                markersize=10,
                markeredgewidth=2.0,
                zorder=23,
                clip_on=False,
            )
    if show_fn:
        for t0, t1 in fn:
            rect = Rectangle(
                (t0, yi - 0.42),
                max(t1 - t0, 0.04),
                0.84,
                fill=True,
                facecolor=ERR,
                alpha=0.12,
                edgecolor=ERR,
                linewidth=2.0,
                linestyle="--",
                hatch="////",
                zorder=20,
                clip_on=False,
            )
            ax.add_patch(rect)
            arts.append(rect)
            ax.text(
                0.5 * (t0 + t1),
                yi + 0.52,
                "FN miss",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=ERR_SOFT,
                zorder=22,
                clip_on=False,
            )
    return arts


def header_ax(ax, text, *, fc, ec, accent=False, wrong=False, right_label=None):
    ax.set_facecolor(fc)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(ec)
        sp.set_linewidth(2.6 if (accent or wrong) else 1.2)
    ax.text(
        0.012,
        0.5,
        text,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=TEXT if (accent or wrong) else MUTED,
        fontfamily="DejaVu Sans",
    )
    if right_label is None:
        if accent:
            right_label = "✓  matches GT"
        elif wrong:
            right_label = "✗  FP / FN vs GT"
    if right_label:
        ax.text(
            0.988,
            0.5,
            right_label,
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=8,
            color=ec,
            fontweight="bold",
            fontfamily="DejaVu Sans",
        )

def build_figure(wav, sr, packs, gt, peaks, focus_span, title, *, for_video=False):
    """packs: dict prior_b, prior_g, ocer_b, ocer_g."""
    names = list(IPT_NAMES)
    tmax = len(wav) / float(sr)
    fig = plt.figure(figsize=(13.6, 11.4), facecolor=BG)
    gs = fig.add_gridspec(
        9,
        1,
        height_ratios=[1.35, 0.32, 1.0, 1.0, 0.38, 1.0, 1.0, 0.32, 1.15],
        hspace=0.14,
        left=0.175,
        right=0.975,
        top=0.955,
        bottom=0.06,
    )

    ax_mel = fig.add_subplot(gs[0, 0])
    style_ax(ax_mel, facecolor="#0a0c10")
    S = librosa.feature.melspectrogram(
        y=wav.astype(np.float32), sr=sr, n_mels=128, fmax=8000
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(
        S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax_mel, cmap="magma"
    )
    ax_mel.set_title(title, fontsize=12, color=TEXT, pad=8, loc="left")
    ax_mel.set_xlabel("")
    ax_mel.set_ylabel("Mel", color=MUTED, fontsize=12, labelpad=16)
    ax_mel.tick_params(colors=MUTED, labelsize=10, pad=8)
    f0, f1 = focus_span
    ax_mel.axvspan(f0, f1, color="#22d3ee", alpha=0.10, lw=0)
    ax_mel.set_xlim(0, tmax)

    # Prior block — visually "wrong"
    ax_ph = fig.add_subplot(gs[1, 0])
    header_ax(
        ax_ph,
        "PRIOR   ·   th = 0.5, no TSOS",
        fc=PRIOR_HDR,
        ec=PRIOR_EDGE,
        wrong=True,
    )
    ax_pb = fig.add_subplot(gs[2, 0], sharex=ax_mel)
    ax_pg = fig.add_subplot(gs[3, 0], sharex=ax_mel)
    draw_roll(
        ax_pb,
        packs["prior_b"],
        None,
        names=names,
        tmax=tmax,
        focus_span=focus_span,
        facecolor=PRIOR_AX,
        desaturate=True,
        bar_alpha=0.75,
        spine=PRIOR_EDGE,
    )
    draw_roll(
        ax_pg,
        packs["prior_g"],
        peaks,
        names=names,
        tmax=tmax,
        focus_span=focus_span,
        facecolor=PRIOR_AX,
        desaturate=True,
        bar_alpha=0.75,
        spine=PRIOR_EDGE,
    )
    # Explicit tremolo errors (the story beat)
    overlay_class_errors(ax_pb, packs["prior_b"], gt, "tremolo", names)
    overlay_class_errors(ax_pg, packs["prior_g"], gt, "tremolo", names)
    ax_pb.set_title("Baseline", fontsize=9, color=ERR_SOFT, loc="right", pad=1)
    ax_pg.set_title("GuzPyramidNet", fontsize=9, color=ERR_SOFT, loc="right", pad=1)
    ax_pb.tick_params(labelbottom=False)
    ax_pg.tick_params(labelbottom=False)
    for ax in (ax_pb, ax_pg):
        for sp in ax.spines.values():
            sp.set_color(PRIOR_EDGE)
            sp.set_linewidth(1.4)

    # OCER block (accent / correct)
    ax_oh = fig.add_subplot(gs[4, 0])
    header_ax(
        ax_oh,
        "FULL OCER   ·   per-class τ  +  TSOS align=5",
        fc=OCER_HDR,
        ec=OCER_EDGE,
        accent=True,
    )
    ax_ob = fig.add_subplot(gs[5, 0], sharex=ax_mel)
    ax_og = fig.add_subplot(gs[6, 0], sharex=ax_mel)
    draw_roll(
        ax_ob,
        packs["ocer_b"],
        None,
        names=names,
        tmax=tmax,
        focus_span=focus_span,
        facecolor=OCER_AX,
        spine=OCER_EDGE,
    )
    draw_roll(
        ax_og,
        packs["ocer_g"],
        None,
        names=names,
        tmax=tmax,
        focus_span=focus_span,
        facecolor=OCER_AX,
        spine=OCER_EDGE,
    )
    ax_ob.set_title("Baseline", fontsize=9, color=OCER_EDGE, loc="right", pad=1)
    ax_og.set_title("GuzPyramidNet", fontsize=9, color=OCER_EDGE, loc="right", pad=1)
    ax_ob.tick_params(labelbottom=False)
    ax_og.tick_params(labelbottom=False)
    for ax in (ax_ob, ax_og):
        for sp in ax.spines.values():
            sp.set_color(OCER_EDGE)
            sp.set_linewidth(1.6)

    # GT
    ax_gh = fig.add_subplot(gs[7, 0])
    header_ax(ax_gh, "GROUND TRUTH", fc=GT_HDR, ec=GT_EDGE)
    ax_gt = fig.add_subplot(gs[8, 0], sharex=ax_mel)
    draw_roll(ax_gt, gt, None, names=names, tmax=tmax, focus_span=focus_span)
    ax_gt.set_xlabel("Time (s)", fontsize=12, labelpad=10, color=MUTED)
    ax_gt.set_title("reference", fontsize=9, color=MUTED, loc="right", pad=1)
    ax_gt.tick_params(axis="x", labelsize=11, pad=8)

    xticks = np.linspace(0, tmax, 5)
    for ax in (ax_pb, ax_pg, ax_ob, ax_og, ax_gt):
        ax.set_xticks(xticks)

    # Group frames in figure coords (after draw).
    # Keep left edge flush with axes so y-tick labels stay outside the frame.
    fig.canvas.draw()
    def group_box(axes, ec, lw=2.0, alpha_face=0.0, fc=None):
        bbs = [ax.get_position() for ax in axes]
        x0 = min(b.x0 for b in bbs) + 0.001
        x1 = max(b.x1 for b in bbs) + 0.008
        y0 = min(b.y0 for b in bbs) - 0.005
        y1 = max(b.y1 for b in bbs) + 0.005
        patch = FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0.002,rounding_size=0.008",
            transform=fig.transFigure,
            facecolor=fc or "none",
            edgecolor=ec,
            linewidth=lw,
            alpha=1.0,
            zorder=0,
            clip_on=False,
        )
        if alpha_face and fc:
            patch.set_facecolor(fc)
            patch.set_alpha(alpha_face)
        fig.patches.append(patch)
        return patch

    group_box([ax_ph, ax_pb, ax_pg], PRIOR_EDGE, lw=2.4)
    group_box([ax_oh, ax_ob, ax_og], OCER_EDGE, lw=2.8)
    group_box([ax_gh, ax_gt], GT_EDGE, lw=1.5)

    roll_axes = [ax_pb, ax_pg, ax_ob, ax_og, ax_gt]
    return fig, ax_mel, roll_axes, tmax


def short_tremolo_span(gt):
    """Return (t0, t1) of the shortest GT tremolo in-window, or None."""
    iv = np.asarray(gt.get("tremolo", np.zeros((0, 2))))
    if iv.size == 0:
        return None
    durs = iv[:, 1] - iv[:, 0]
    i = int(np.argmin(durs))
    return float(iv[i, 0]), float(iv[i, 1])


def render_compare(
    wav,
    sr,
    packs,
    gt,
    peaks,
    focus_span,
    out_mp4: Path,
    out_png: Path,
    title: str,
):
    names = list(IPT_NAMES)
    events = panels.gt_active_events(gt, names)
    short = short_tremolo_span(gt)
    n_frames = int(np.ceil((len(wav) / float(sr)) * FPS))

    fig, ax_mel, roll_axes, tmax = build_figure(
        wav, sr, packs, gt, peaks, focus_span, title, for_video=True
    )
    # static snapshot mid-short-tremolo if available
    snap_t = 0.5 * (short[0] + short[1]) if short else tmax * 0.35

    playheads = [
        ax.axvline(0.0, color=PLAYHEAD, lw=1.7, zorder=30)
        for ax in [ax_mel, *roll_axes]
    ]
    badge = ax_mel.text(
        0.01,
        0.90,
        "",
        transform=ax_mel.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        color=BG,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc=PLAYHEAD, ec="none"),
        zorder=40,
    )
    callout = ax_mel.text(
        0.99,
        0.90,
        "",
        transform=ax_mel.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color=TEXT,
        bbox=dict(boxstyle="round,pad=0.4", fc="#064e3b", ec=OCER_EDGE, lw=1.5),
        zorder=40,
        visible=False,
    )
    box_artists = []

    def clear_boxes():
        nonlocal box_artists
        for a in box_artists:
            a.remove()
        box_artists = []

    def active_at(t):
        return [e for e in events if e[2] <= t < e[3]]

    def update(t):
        clear_boxes()
        for ph in playheads:
            ph.set_xdata([t, t])
        act = active_at(t)
        if act:
            ranked = sorted(
                act,
                key=lambda e: (0 if e[0] == "plucks" else 1, e[3] - e[2]),
                reverse=True,
            )
            for bi, (_name, yi, t0, t1) in enumerate(ranked):
                primary = bi == 0
                # pad left slightly so box isn't clipped by the y-axis spine
                x0 = max(0.0, t0) - (0.01 if t0 <= 0.02 else 0.0)
                for ax in roll_axes:
                    rect = Rectangle(
                        (x0, yi - 0.40),
                        max(t1 - x0, 0.02),
                        0.80,
                        fill=False,
                        linewidth=2.6 if primary else 1.3,
                        edgecolor=HL_PRIMARY if primary else HL_SECOND,
                        linestyle="-" if primary else "--",
                        zorder=25,
                        clip_on=False,
                    )
                    ax.add_patch(rect)
                    box_artists.append(rect)
            seen = []
            for e in ranked:
                if e[0] not in seen:
                    seen.append(e[0])
            badge.set_text("  ".join(seen))
            badge.set_visible(True)
        else:
            badge.set_text("")
            badge.set_visible(False)

        # Stronger wrong→right callout on short tremolo
        if short and short[0] - 0.15 <= t < short[1] + 0.05:
            callout.set_text("PRIOR wrong (FN / FP)   →   OCER correct")
            callout.set_visible(True)
        else:
            callout.set_visible(False)

    # static figure at snap
    update(snap_t)
    fig.savefig(out_png, dpi=200, facecolor=fig.get_facecolor())
    fig.savefig(out_png.with_suffix(".pdf"), facecolor=fig.get_facecolor())
    print("wrote", out_png)
    print("wrote", out_png.with_suffix(".pdf"))

    tmp = Path(tempfile.mkdtemp(prefix="chunk64_cmp_"))
    print(f"rendering {n_frames} frames → {tmp}", flush=True)
    for fi in range(n_frames):
        t = min(fi / float(FPS), tmax)
        update(t)
        fig.savefig(tmp / f"frame_{fi:05d}.png", dpi=DPI, facecolor=fig.get_facecolor())
        if fi % 60 == 0:
            print(f"  frame {fi}/{n_frames}", flush=True)
    plt.close(fig)

    wav_tmp = tmp / "audio.wav"
    sf.write(str(wav_tmp), wav, sr)
    silent = tmp / "silent.mp4"
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(tmp / "frame_%05d.png"),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            str(silent),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(silent),
            "-i",
            str(wav_tmp),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(out_mp4),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for p in tmp.glob("*"):
        p.unlink()
    tmp.rmdir()
    print("wrote", out_mp4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    apply_experiment_config(
        resolve_config_for_run(panels.GUZ_RUN), run_dir=str(panels.GUZ_RUN)
    )
    wav_dir, csv_dir = panels.dataset_paths()
    tracks = load_test_tracks(wav_dir, csv_dir, "test")
    flat = [(t, li) for t in tracks for li in range(len(t["X"]))]
    pieces = [(flat[g][0], flat[g][1], g) for g in panels.CONTEXT_GLOBALS]
    sr = config_mod.MERT_SAMPLE_RATE

    wav_parts = []
    for t, li, _g in pieces:
        x = np.asarray(t["X"][li], dtype=np.float32)
        chunk0 = li * 5
        lo = max(panels.ABS0, chunk0) - chunk0
        hi = min(panels.ABS1, chunk0 + 5) - chunk0
        if hi > lo:
            wav_parts.append(x[int(round(lo * sr)) : int(round(hi * sr))])
    wav = np.concatenate(wav_parts)

    Ys = [np.asarray(t["Y"][li], np.float32) for t, li, _ in pieces]
    Yos = [np.asarray(t["Y_o"][li], np.float32) for t, li, _ in pieces]
    Xs = [t["X"][li] for t, li, _ in pieces]
    abs_t0s = [li * 5 for _, li, _ in pieces]

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )
    print("infer baseline...", flush=True)
    base = panels.build_model(panels.BASE_RUN, panels.BASE_CKPT)
    b_ipt, b_tar, b_on, b_ton, b_pitch = panels.infer_chunks(
        base, processor, Xs, Ys, Yos
    )
    del base
    torch.cuda.empty_cache()
    print("infer Guz...", flush=True)
    guz = panels.build_model(panels.GUZ_RUN, panels.GUZ_CKPT)
    g_ipt, g_tar, g_on, g_ton, g_pitch = panels.infer_chunks(
        guz, processor, Xs, Ys, Yos
    )
    del guz
    torch.cuda.empty_cache()

    def decode_abs(ipt, on, pitch, ton, tar, *, tsos, oth_pc, fth_pc, is_gt=False):
        items = []
        for i in range(len(ipt)):
            if is_gt:
                d = panels.gt_intervals(ton[i], tar[i])
            else:
                d = panels.per_class_intervals(
                    on[i],
                    ipt[i],
                    pitch[i],
                    onset_th=0.5,
                    frame_th=0.5,
                    onset_th_pc=oth_pc,
                    frame_th_pc=fth_pc,
                    tsos=tsos,
                    align=panels.ALIGN if tsos else 0,
                )
            items.append((d, abs_t0s[i]))
        return panels.crop_to_window(
            panels.pack_abs(items), panels.ABS0, panels.ABS1, by_overlap=True
        )

    gt = decode_abs(
        b_ipt, b_on, b_pitch, b_ton, b_tar, tsos=False, oth_pc=None, fth_pc=None, is_gt=True
    )
    prior_b = decode_abs(
        b_ipt, b_on, b_pitch, b_ton, b_tar, tsos=False, oth_pc=None, fth_pc=None
    )
    prior_g = decode_abs(
        g_ipt, g_on, g_pitch, g_ton, g_tar, tsos=False, oth_pc=None, fth_pc=None
    )
    base_th = json.loads(
        (panels.BASE_RUN / "ocer_decoders" / "summary.json").read_text()
    )["decoders"]["full_ocer"]
    guz_th = json.loads(
        (panels.GUZ_RUN / "ocer_decoders" / "summary.json").read_text()
    )["decoders"]["full_ocer"]
    ocer_b = decode_abs(
        b_ipt,
        b_on,
        b_pitch,
        b_ton,
        b_tar,
        tsos=True,
        oth_pc=base_th["onset_th_per_class"],
        fth_pc=base_th["frame_th_per_class"],
    )
    ocer_g = decode_abs(
        g_ipt,
        g_on,
        g_pitch,
        g_ton,
        g_tar,
        tsos=True,
        oth_pc=guz_th["onset_th_per_class"],
        fth_pc=guz_th["frame_th_per_class"],
    )

    def pin(est):
        return {n: panels.display_intervals(est[n], gt[n]) for n in IPT_NAMES}

    packs = {
        "prior_b": pin(prior_b),
        "prior_g": pin(prior_g),
        "ocer_b": pin(ocer_b),
        "ocer_g": pin(ocer_g),
    }

    # peaks on Guz prior (display time)
    peaks = []
    for i, (_, li, _g) in enumerate(pieces):
        t0 = li * 5
        on = g_on[i].reshape(-1)
        tr = g_ipt[i][panels.TREMOLO_IDX]
        for p in panels.rising_peaks(on, 0.5):
            if p >= len(tr) or tr[p] <= 0.5:
                continue
            abs_t = t0 + p / FEATURE_RATE
            if panels.ABS0 <= abs_t < panels.ABS1:
                peaks.append(abs_t - panels.ABS0)

    focus_span = (35.0 - panels.ABS0, 40.0 - panels.ABS0)
    title = (
        f"Prior vs Full OCER  ·  track 58  ·  {panels.ABS0:g}–{panels.ABS1:g} s  "
        f"·  chunk {panels.GLOBAL_FOCUS}  ·  seed 2027"
    )
    render_compare(
        wav,
        sr,
        packs,
        gt,
        peaks,
        focus_span,
        OUT / "vid_chunk64_prior_vs_ocer.mp4",
        OUT / "fig_chunk64_prior_vs_ocer.png",
        title,
    )
    # also pdf of static
    # re-open from png is enough; write pdf via quick rebuild at snap
    print("done →", OUT)


if __name__ == "__main__":
    main()
