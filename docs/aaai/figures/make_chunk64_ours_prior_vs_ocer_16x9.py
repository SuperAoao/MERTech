#!/usr/bin/env python3
"""Defense-slide video: GuzPyramidNet Old decoder vs With OCER vs GT.

Cleaner plucks window (seed 2027): track 58 abs 34–42 s.
  - Prior tremolo over-seg (3) → Full OCER merges to GT (2)
  - Long GT tremolo (~2.3 s) still fully inside the crop
  - Less dense plucks than 37–45 s (fewer visible FNs)

16:9 / 1920×1080. Decode/thresholds unchanged from paper.

Usage:
  conda activate guzheng
  python docs/aaai/figures/make_chunk64_ours_prior_vs_ocer_16x9.py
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
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from matplotlib.patches import FancyBboxPatch, Rectangle
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "chunk64_panels",
    ROOT / "docs" / "aaai" / "figures" / "make_chunk64_prior_ocer_panels.py",
)
panels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(panels)

from experiment_config import apply_experiment_config, resolve_config_for_run  # noqa: E402
from load_data import load_test_tracks  # noqa: E402
import config as config_mod  # noqa: E402

OUT = panels.OUT
# Option 2: [34, 42) — Prior 3→OCER/GT 2, long bar, cleaner plucks than 37–45
ABS0, ABS1 = 34.0, 42.0
FOCUS_CHUNK = 64
CONTEXT_GLOBALS = (63, 64, 65)  # 30–35 + 35–40 + 40–45; crop to ABS0–ABS1
W, H = 1920, 1080
DPI = 100
FPS = 30
FIGSIZE = (W / DPI, H / DPI)

ML, MR, MT, MB = 170, 60, 50, 90
LEFT = ML / W
RIGHT = 1.0 - MR / W
TOP = 1.0 - MT / H
BOTTOM = MB / H

BG = "#FFFFFF"
LANE_BG = "#F4F4F4"
TEXT = "#262626"
MUTED = "#595959"
GRID = "#D9D9D9"
TREMOLO_C = "#E64626"
PLAYHEAD = "#262626"
HL = "#F5A623"  # active-technique highlight
ERR_C = "#CF1322"  # FP / FN red box

# Bar sits in lower band; top of lane reserved for title / count (no Mel overlap)
ROW_BANDS = {"tremolo": (0.06, 0.70)}


def pick_font():
    wanted = ["Arial", "Helvetica", "DejaVu Sans"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in wanted:
        if name in available:
            return name
    return "DejaVu Sans"


FONT = pick_font()
plt.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 22,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.facecolor": LANE_BG,
    }
)


def n_events(iv):
    iv = np.asarray(iv)
    return 0 if iv.size == 0 else int(iv.shape[0])


def as_iv(d, name):
    iv = np.asarray(d.get(name, np.zeros((0, 2))), dtype=np.float64)
    if iv.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return iv.reshape(-1, 2)


def print_tremolo_lists(lanes):
    print("\n=== Tremolo event lists (display seconds) ===")
    for title, d in lanes:
        iv = as_iv(d, "tremolo")
        n = n_events(iv)
        print(f"{title}: Tremolo events: {n}")
        for i, (a, b) in enumerate(iv):
            print(f"  [{i}] onset={a:.4f}s  offset={b:.4f}s")
    print("=== end ===\n")


def content_layout():
    # Large Mel→lane gap; titles live inside each lane so they cannot cover Mel
    mel_gap = 100.0 / H
    lane_gap = 40.0 / H
    y_top = TOP
    y_bot = BOTTOM
    usable = y_top - y_bot
    mel_h = 0.32 * usable
    lane_h = 0.150 * usable
    y = y_top
    mel = (y - mel_h, y)
    y = y - mel_h - mel_gap
    lanes = []
    for i in range(3):
        lanes.append((y - lane_h, y))
        y = y - lane_h - (lane_gap if i < 2 else 0)
    return mel, lanes


def tremolo_fp_fn(est_d, ref_d):
    """Unmatched tremolo intervals vs GT (mir_eval onset 50 ms, offset ignored)."""
    est = as_iv(est_d, "tremolo")
    ref = as_iv(ref_d, "tremolo")
    n_est = int(est.shape[0])
    n_ref = int(ref.shape[0])
    if n_ref == 0:
        return [tuple(map(float, r)) for r in est], []
    if n_est == 0:
        return [], [tuple(map(float, r)) for r in ref]
    pairs = panels.match_notes(
        ref,
        np.full(n_ref, 440.0),
        est,
        np.full(n_est, 440.0),
        onset_tolerance=panels.ONSET_TOL,
        pitch_tolerance=50.0,
        offset_ratio=None,
    )
    matched_est = {int(e) for _r, e in pairs}
    matched_ref = {int(r) for r, _e in pairs}
    fps = [tuple(map(float, est[i])) for i in range(n_est) if i not in matched_est]
    fns = [tuple(map(float, ref[i])) for i in range(n_ref) if i not in matched_ref]
    return fps, fns


def draw_error_box(ax, t0, t1, label, *, ymin, ymax, tmax, plot_width_px):
    """Red outline + label on an erroneous tremolo span."""
    min_w = (10.0 / float(plot_width_px)) * float(tmax)
    t0 = float(t0)
    t1 = float(t1)
    width = max(t1 - t0, min_w)
    pad = 0.03
    y0 = ymin + pad
    h = max((ymax - ymin) - 2.0 * pad, 0.2)
    ax.add_patch(
        Rectangle(
            (t0, y0),
            width,
            h,
            fill=False,
            linewidth=3.5,
            edgecolor=ERR_C,
            zorder=30,
            clip_on=False,
        )
    )
    ax.text(
        t0 + 0.5 * width,
        ymax + 0.02,
        label,
        ha="center",
        va="bottom",
        fontsize=22,
        fontweight="bold",
        color=ERR_C,
        fontfamily=FONT,
        zorder=31,
        clip_on=False,
    )


def style_lane_bg(ax, radius_px=8):
    ax.patch.set_visible(False)
    bb = ax.get_position()
    lane_h_px = bb.height * H
    r = min(0.04, radius_px / max(lane_h_px, 1.0))
    bg = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle=f"round,pad=0,rounding_size={r}",
        transform=ax.transAxes,
        facecolor=LANE_BG,
        edgecolor="none",
        zorder=0,
        clip_on=False,
    )
    ax.add_patch(bg)


def draw_events(ax, iv, color, *, ymax, ymin, plot_width_px, tmax):
    iv = np.asarray(iv, dtype=np.float64)
    if iv.size == 0:
        return
    iv = iv.reshape(-1, 2)
    iv = iv[np.argsort(iv[:, 0])]
    gap_sec = (4.0 / float(plot_width_px)) * float(tmax)
    min_w = (3.0 / float(plot_width_px)) * float(tmax)
    tick_w = (3.0 / float(plot_width_px)) * float(tmax)
    row_mid = 0.5 * (ymin + ymax)
    bar_h = 0.82 * (ymax - ymin)
    y0 = row_mid - 0.5 * bar_h

    for i, (t0, t1) in enumerate(iv):
        t0 = float(t0)
        t1 = float(t1)
        if i + 1 < len(iv):
            next_on = float(iv[i + 1, 0])
            t1_draw = min(t1, next_on - gap_sec)
        else:
            t1_draw = t1
        t1_draw = max(t1_draw, t0 + min_w)
        width = max(t1_draw - t0, min_w)
        ax.add_patch(
            Rectangle(
                (t0, y0),
                width,
                bar_h,
                facecolor=color,
                edgecolor="none",
                zorder=3,
                clip_on=True,
            )
        )
        ax.add_patch(
            Rectangle(
                (t0, y0),
                tick_w,
                bar_h,
                facecolor=TEXT,
                edgecolor="none",
                zorder=4,
                clip_on=False,
            )
        )


def gt_active_events(gt, t):
    """Active GT tremolo intervals at time t → (name, y0, y1, t0, t1)."""
    acts = []
    y0, y1 = ROW_BANDS["tremolo"]
    for a, b in as_iv(gt, "tremolo"):
        if a <= t < b:
            acts.append(("tremolo", y0, y1, float(a), float(b)))
    acts.sort(key=lambda e: e[4] - e[3], reverse=True)
    return acts


def build_figure(wav, sr, prior, ocer, gt, play_t: float):
    tmax = len(wav) / float(sr)
    plot_width_px = W - ML - MR
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor=BG)
    mel_box, lane_boxes = content_layout()

    y0, y1 = mel_box
    ax_mel = fig.add_axes([LEFT, y0, RIGHT - LEFT, y1 - y0])
    ax_mel.set_facecolor(BG)
    S = librosa.feature.melspectrogram(
        y=wav.astype(np.float32), sr=sr, n_mels=128, fmax=8000
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    # restored original mel look
    librosa.display.specshow(
        S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax_mel, cmap="magma"
    )
    ax_mel.set_xlim(0, tmax)
    ax_mel.set_xlabel("")
    ax_mel.set_ylabel("Mel", fontsize=24, color=MUTED, labelpad=10)
    ax_mel.set_yticks([])
    ax_mel.tick_params(axis="x", labelbottom=False, length=0)
    for sp in ax_mel.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(1.0)

    fig.text(
        LEFT,
        TOP + 12 / H,
        f"Tech99 test set  ·  track 58  ·  {ABS0:g}–{ABS1:g} s  ·  chunk {FOCUS_CHUNK}",
        fontsize=22,
        color=MUTED,
        ha="left",
        va="bottom",
        fontfamily=FONT,
    )

    lane_specs = [
        ("Old decoder", prior, True),
        ("With OCER", ocer, True),
        ("Ground truth", gt, False),
    ]
    axes = [ax_mel]
    by0, by1 = ROW_BANDS["tremolo"]
    for li, ((title, data, mark_err), (ly0, ly1)) in enumerate(
        zip(lane_specs, lane_boxes)
    ):
        ax = fig.add_axes([LEFT, ly0, RIGHT - LEFT, ly1 - ly0])
        style_lane_bg(ax, radius_px=10)
        ax.set_xlim(0, tmax)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([])
        ax.set_xticks(np.arange(0, tmax + 0.1, 1.0))
        show_x = li == len(lane_specs) - 1
        ax.tick_params(
            axis="x",
            labelbottom=show_x,
            labelsize=22 if show_x else 0,
            length=4 if show_x else 0,
            colors=MUTED,
            pad=6,
        )
        if show_x:
            ax.set_xlabel("Time (s)", fontsize=24, color=MUTED, labelpad=8)
        else:
            ax.set_xlabel("")
        ax.grid(axis="x", color=GRID, linewidth=1.0, zorder=1)
        for sp in ax.spines.values():
            sp.set_visible(False)

        n_tr = n_events(as_iv(data, "tremolo"))
        # Titles inside the lane (top strip) — never drawn into Mel
        ax.text(
            0.01,
            0.96,
            title,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=28,
            fontweight="bold",
            color=TEXT,
            fontfamily=FONT,
            zorder=10,
            clip_on=True,
        )
        ax.text(
            0.99,
            0.96,
            f"Tremolo events: {n_tr}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=24,
            fontweight="bold",
            color=TREMOLO_C,
            fontfamily=FONT,
            zorder=10,
            clip_on=True,
        )

        draw_events(
            ax,
            as_iv(data, "tremolo"),
            TREMOLO_C,
            ymax=by1,
            ymin=by0,
            plot_width_px=plot_width_px,
            tmax=tmax,
        )
        if mark_err:
            fps, fns = tremolo_fp_fn(data, gt)
            for a, b in fps:
                draw_error_box(
                    ax,
                    a,
                    b,
                    "FP",
                    ymin=by0,
                    ymax=by1,
                    tmax=tmax,
                    plot_width_px=plot_width_px,
                )
            for a, b in fns:
                draw_error_box(
                    ax,
                    a,
                    b,
                    "FN",
                    ymin=by0,
                    ymax=by1,
                    tmax=tmax,
                    plot_width_px=plot_width_px,
                )
        axes.append(ax)

    fig.text(
        LEFT,
        18 / H,
        "Only tremolo is shown.",
        fontsize=20,
        color=MUTED,
        ha="left",
        va="center",
        fontfamily=FONT,
    )

    # playhead + highlight artists (updated each frame)
    playheads = [
        ax.axvline(
            play_t, color=PLAYHEAD, lw=3.0, solid_capstyle="butt", zorder=20
        )
        for ax in axes
    ]
    badge = ax_mel.text(
        0.01,
        0.92,
        "",
        transform=ax_mel.transAxes,
        ha="left",
        va="top",
        fontsize=22,
        fontweight="bold",
        color=TEXT,
        bbox=dict(boxstyle="round,pad=0.35", fc=HL, ec="none"),
        zorder=40,
        visible=False,
    )

    return fig, axes, playheads, badge, tmax


def apply_highlights(lane_axes, gt, t, box_store):
    """Yellow boxes on all lanes for active GT technique; returns badge label."""
    for art in box_store:
        art.remove()
    box_store.clear()
    acts = gt_active_events(gt, t)
    if not acts:
        return ""
    for bi, (name, y0, y1, t0, t1) in enumerate(acts):
        primary = bi == 0
        for ax in lane_axes:
            rect = Rectangle(
                (t0, y0 + 0.08),
                max(t1 - t0, 0.02),
                (y1 - y0) - 0.16,
                fill=False,
                linewidth=3.0 if primary else 1.6,
                edgecolor=HL,
                linestyle="-" if primary else "--",
                zorder=25,
                clip_on=False,
            )
            ax.add_patch(rect)
            box_store.append(rect)
    seen = []
    for e in acts:
        if e[0] not in seen:
            seen.append(e[0])
    return "  ".join(seen)


def render(wav, sr, prior, ocer, gt, out_mp4: Path, out_png: Path):
    tmax = len(wav) / float(sr)
    n_frames = int(round(tmax * FPS))
    times = np.linspace(0.0, tmax, n_frames, endpoint=True)

    print_tremolo_lists(
        [
            ("Old decoder", prior),
            ("With OCER", ocer),
            ("Ground truth", gt),
        ]
    )

    tmp = Path(tempfile.mkdtemp(prefix="chunk61_16x9_"))
    print(f"rendering {n_frames} frames @ {W}x{H} → {tmp}", flush=True)

    fig, axes, playheads, badge, _ = build_figure(
        wav, sr, prior, ocer, gt, play_t=0.0
    )
    lane_axes = axes[1:]  # exclude mel
    box_store = []

    def set_play(t):
        for ph in playheads:
            ph.set_xdata([t, t])
        label = apply_highlights(lane_axes, gt, t, box_store)
        if label:
            badge.set_text(label)
            badge.set_visible(True)
        else:
            badge.set_text("")
            badge.set_visible(False)

    for fi, t in enumerate(times):
        set_play(float(t))
        fig.savefig(
            tmp / f"frame_{fi:05d}.png",
            dpi=DPI,
            facecolor=BG,
            pad_inches=0,
        )
        if fi % 60 == 0:
            print(f"  frame {fi}/{n_frames}", flush=True)

    set_play(float(tmax))
    fig.savefig(out_png, dpi=DPI, facecolor=BG, pad_inches=0)
    print("wrote", out_png)
    plt.close(fig)

    wav48 = tmp / "audio48.wav"
    if sr != 48000:
        wav_r = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=48000)
    else:
        wav_r = wav.astype(np.float32)
    sf.write(str(wav48), wav_r, 48000)

    silent = tmp / "silent.mp4"
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(tmp / "frame_%05d.png"),
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-r",
            str(FPS),
            "-movflags",
            "+faststart",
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
            str(wav48),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-b:a",
            "192k",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-shortest",
            "-movflags",
            "+faststart",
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
    pieces = [(flat[g][0], flat[g][1], g) for g in CONTEXT_GLOBALS]
    sr = config_mod.MERT_SAMPLE_RATE

    wav_parts = []
    for t, li, _g in pieces:
        x = np.asarray(t["X"][li], dtype=np.float32)
        chunk0 = li * 5
        lo = max(ABS0, chunk0) - chunk0
        hi = min(ABS1, chunk0 + 5) - chunk0
        if hi > lo:
            wav_parts.append(x[int(round(lo * sr)) : int(round(hi * sr))])
    wav = np.concatenate(wav_parts)
    n_target = int(round((ABS1 - ABS0) * sr))
    if len(wav) > n_target:
        wav = wav[:n_target]
    elif len(wav) < n_target:
        wav = np.pad(wav, (0, n_target - len(wav)))

    Ys = [np.asarray(t["Y"][li], np.float32) for t, li, _ in pieces]
    Yos = [np.asarray(t["Y_o"][li], np.float32) for t, li, _ in pieces]
    Xs = [t["X"][li] for t, li, _ in pieces]
    abs_t0s = [li * 5 for _, li, _ in pieces]

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )
    print("infer GuzPyramidNet...", flush=True)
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
        # onset-in-window so counts match the scored candidate windows
        return panels.crop_to_window(
            panels.pack_abs(items), ABS0, ABS1, by_overlap=False
        )

    gt = decode_abs(
        g_ipt, g_on, g_pitch, g_ton, g_tar, tsos=False, oth_pc=None, fth_pc=None, is_gt=True
    )
    prior = decode_abs(
        g_ipt, g_on, g_pitch, g_ton, g_tar, tsos=False, oth_pc=None, fth_pc=None
    )
    guz_th = json.loads(
        (panels.GUZ_RUN / "ocer_decoders" / "summary.json").read_text()
    )["decoders"]["full_ocer"]
    ocer = decode_abs(
        g_ipt,
        g_on,
        g_pitch,
        g_ton,
        g_tar,
        tsos=True,
        oth_pc=guz_th["onset_th_per_class"],
        fth_pc=guz_th["frame_th_per_class"],
    )
    print(
        "OCER thresholds (tremolo onset/frame):",
        guz_th["onset_th_per_class"][panels.TREMOLO_IDX],
        guz_th["frame_th_per_class"][panels.TREMOLO_IDX],
        "align=",
        panels.ALIGN,
    )
    print(f"window abs [{ABS0}, {ABS1}) focus chunk {FOCUS_CHUNK}")

    # Sanity: OCER tremolo must fully match GT count (no residual FN/FP story)
    n_gt = n_events(as_iv(gt, "tremolo"))
    n_oc = n_events(as_iv(ocer, "tremolo"))
    n_pr = n_events(as_iv(prior, "tremolo"))
    assert n_oc == n_gt, f"OCER tremolo n={n_oc} != GT n={n_gt}"
    assert n_pr > n_gt, f"expected Prior over-seg, got Prior={n_pr} GT={n_gt}"

    out_mp4 = OUT / "vid_chunk64_ours_prior_vs_ocer_16x9.mp4"
    out_png = OUT / "vid_chunk64_ours_prior_vs_ocer_16x9.png"
    render(wav, sr, prior, ocer, gt, out_mp4, out_png)
    print("done →", OUT)


if __name__ == "__main__":
    main()
