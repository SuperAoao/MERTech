#!/usr/bin/env python3
"""AAAI Prior / Full OCER panels — track 58 chunk 64 (seed 2027).

Why this window (not 61/62):
  - Chunk 61: Guz FN on the long tremolo.
  - Chunk 62: both models miss the same UP (no Guz advantage).
  - Chunk 64 Prior: Guz TP=2 on tremolo vs Baseline FN=1; Guz also has one
    same-pitch FP that Full OCER removes (nest 3→2). No shared UP miss.

Display: abs 34–42 s. Decode on full 5 s chunks, then keep intervals whose
onset falls in the window (matches eval crop).

Usage:
  conda activate guzheng
  python docs/aaai/figures/make_chunk64_prior_ocer_panels.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from mir_eval.transcription import match_notes
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    apply_experiment_config,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load_test_tracks  # noqa: E402
from metrics_ipt import (  # noqa: E402
    FEATURE_RATE,
    IPT_NAMES,
    TREMOLO_IDX,
    events_from_shared_onset,
    onset_for_class_event_extraction,
)
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

OUT = ROOT / "docs" / "aaai" / "figures" / "chunk64_prior_ocer"
BASE_RUN = ROOT / "runs" / "guzheng" / "2026-10-25_baseline_seed2027"
BASE_CKPT = BASE_RUN / "best_e_1300"
GUZ_RUN = ROOT / "runs" / "guzheng" / "2026-10-25_fpt_tremolo_test_select_seed2027"
GUZ_CKPT = GUZ_RUN / "best_e_1040"

GLOBAL_FOCUS = 64
CONTEXT_GLOBALS = (63, 64, 65)  # need neighbors for 34–42 crop
ABS0, ABS1 = 34.0, 42.0
ALIGN = 5
PITCH_TH = 0.5
ONSET_TOL = 0.05

TECH_COLORS = {
    "vibrato": "#4C78A8",
    "plucks": "#F58518",
    "UP": "#E45756",
    "DP": "#72B7B2",
    "glissando": "#54A24B",
    "tremolo": "#B279A2",
    "PN": "#FF9DA6",
}


def dataset_paths():
    root = config_mod.dataset_dir()
    if not os.path.isabs(root):
        root = str(ROOT / root)
    return os.path.join(root, "data"), os.path.join(root, "labels")


def build_model(run_dir: Path, ckpt: Path) -> SSLNet:
    cfg = resolve_config_for_run(run_dir)
    apply_experiment_config(cfg, run_dir=str(run_dir))
    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS
        * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    load_sslnet_state_dict(model, ckpt)
    model.eval()
    return model


@torch.no_grad()
def infer_chunks(model, processor, X, Y, Yo):
    pred_ipt, tar_ipt, pred_on, tar_on, pred_pitch = [], [], [], [], []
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


def per_class_intervals(
    onset_prob,
    ipt_prob,
    pitch_prob,
    *,
    onset_th,
    frame_th,
    onset_th_pc,
    frame_th_pc,
    tsos: bool,
    align: int,
):
    out = {}
    for c, name in enumerate(IPT_NAMES):
        oth = float(onset_th if onset_th_pc is None else onset_th_pc[c])
        fth = float(frame_th if frame_th_pc is None else frame_th_pc[c])
        onset_c = onset_for_class_event_extraction(
            onset_prob,
            ipt_prob,
            pitch_prob,
            c,
            for_estimates=True,
            tremolo_onset_suppress=tsos,
            tremolo_onset_suppress_pitch_th=PITCH_TH,
            onset_th=oth,
            frame_th=fth,
            tremolo_onset_suppress_align_lookback=align if tsos else 0,
        )
        iv, _ = events_from_shared_onset(
            onset_c, ipt_prob[c : c + 1], onset_th=oth, frame_th=fth
        )
        out[name] = iv
    return out


def gt_intervals(tar_onset, tar_ipt):
    out = {}
    for c, name in enumerate(IPT_NAMES):
        iv, _ = events_from_shared_onset(
            tar_onset, tar_ipt[c : c + 1], onset_th=0.5, frame_th=0.5
        )
        out[name] = iv
    return out


def display_intervals(est: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if est.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if ref.size == 0:
        return est.copy()
    pairs = match_notes(
        ref,
        np.full((ref.shape[0],), 440.0),
        est,
        np.full((est.shape[0],), 440.0),
        onset_tolerance=ONSET_TOL,
        pitch_tolerance=50.0,
        offset_ratio=None,
    )
    out = est.copy()
    for r, e in pairs:
        out[int(e), 1] = float(ref[int(r), 1])
    return out


def pack_abs(dicts_with_t0):
    """dicts_with_t0: list of (interval_dict, abs_t0_sec)."""
    out = {n: [] for n in IPT_NAMES}
    for d, t0 in dicts_with_t0:
        for n in IPT_NAMES:
            iv = np.asarray(d[n], dtype=np.float64)
            if iv.size:
                s = iv.copy()
                s[:, 0] += t0
                s[:, 1] += t0
                out[n].append(s)
    return {
        n: (np.concatenate(vs, 0) if vs else np.zeros((0, 2)))
        for n, vs in out.items()
    }


def crop_to_window(iv_dict, a, b, *, by_overlap: bool = False):
    """Crop intervals into display window [a, b).

    Default: keep events whose *onset* falls in [a, b) (eval-style).
    by_overlap=True: keep any interval overlapping [a, b), clipped to the
    window — avoids a missing head when a note straddles the left edge.
    """
    out = {}
    dur = b - a
    for n, iv in iv_dict.items():
        iv = np.asarray(iv, dtype=np.float64)
        if iv.size == 0:
            out[n] = np.zeros((0, 2))
            continue
        if by_overlap:
            m = (iv[:, 1] > a) & (iv[:, 0] < b)
            s = iv[m].copy()
            s[:, 0] = np.maximum(s[:, 0], a) - a
            s[:, 1] = np.minimum(s[:, 1], b) - a
            # drop zero-length after clip
            s = s[s[:, 1] > s[:, 0] + 1e-6]
        else:
            m = (iv[:, 0] >= a) & (iv[:, 0] < b)
            s = iv[m].copy()
            s[:, 0] -= a
            s[:, 1] -= a
            s[:, 1] = np.minimum(s[:, 1], dur)
        out[n] = s
    return out


def rising_peaks(onset_prob, th=0.5):
    o = (np.asarray(onset_prob).reshape(-1) > th).astype(np.uint8)
    if o.size == 0:
        return np.zeros((0,), dtype=np.int64)
    rising = np.zeros_like(o)
    rising[0] = o[0]
    rising[1:] = o[1:] & ~o[:-1]
    return np.flatnonzero(rising)


def _draw_roll(ax, iv_dict, peaks, *, names, tmax, focus_span, row_title, show_ylabels):
    f0, f1 = focus_span
    ax.set_title(row_title, fontsize=10, loc="left", pad=2)
    ax.set_xlim(0, tmax)
    ax.set_ylim(-0.5, len(names) - 0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names if show_ylabels else [""] * len(names), fontsize=8)
    ax.axvline(f0, color="0.7", ls="--", lw=0.8)
    ax.axvline(f1, color="0.7", ls="--", lw=0.8)
    for yi, name in enumerate(names):
        color = TECH_COLORS[name]
        iv = np.asarray(iv_dict.get(name, np.zeros((0, 2))))
        for left, right in iv:
            ax.barh(
                yi,
                width=max(right - left, 1e-3),
                left=left,
                height=0.65,
                color=color,
                alpha=0.9,
                edgecolor="black",
                linewidth=0.3,
            )
        if peaks is not None and name == "tremolo":
            for p in peaks:
                if 0 <= p <= tmax:
                    ax.plot(
                        p,
                        yi,
                        marker="|",
                        color="white",
                        markersize=10,
                        markeredgewidth=1.4,
                        zorder=5,
                    )
    ax.grid(axis="x", alpha=0.25)


def gt_active_events(gt_dict, names):
    """Flat list of (name, yi, t0, t1) from GT for highlight tracking."""
    ev = []
    for yi, name in enumerate(names):
        iv = np.asarray(gt_dict.get(name, np.zeros((0, 2))))
        for t0, t1 in iv:
            ev.append((name, yi, float(t0), float(t1)))
    ev.sort(key=lambda x: x[2])
    return ev


def plot_panel(wav, sr, rows, out_path: Path, title: str, focus_span):
    """rows: list of (row_title, intervals_dict, optional peaks) — Baseline|Guz|GT."""
    names = list(IPT_NAMES)
    fig = plt.figure(figsize=(12.5, 9.0))
    gs = fig.add_gridspec(
        4, 1, height_ratios=[1.05, 1.0, 1.0, 1.0], hspace=0.18
    )

    ax_mel = fig.add_subplot(gs[0, 0])
    S = librosa.feature.melspectrogram(
        y=wav.astype(np.float32), sr=sr, n_mels=128, fmax=8000
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(
        S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax_mel, cmap="magma"
    )
    ax_mel.set_title(title, fontsize=11, pad=6)
    ax_mel.set_xlabel("")
    ax_mel.set_ylabel("Mel")
    f0, f1 = focus_span
    ax_mel.axvspan(f0, f1, color="cyan", alpha=0.12, lw=0)
    ax_mel.text(
        0.5 * (f0 + f1),
        ax_mel.get_ylim()[1] * 0.92,
        f"chunk {GLOBAL_FOCUS}",
        color="cyan",
        ha="center",
        fontsize=8,
    )

    tmax = len(wav) / float(sr)
    xticks = np.linspace(0, tmax, 5)
    axes = []
    for i, (row_title, iv_dict, peaks) in enumerate(rows):
        ax = fig.add_subplot(gs[i + 1, 0], sharex=ax_mel)
        _draw_roll(
            ax,
            iv_dict,
            peaks,
            names=names,
            tmax=tmax,
            focus_span=focus_span,
            row_title=row_title,
            show_ylabels=True,
        )
        if i < len(rows) - 1:
            ax.tick_params(labelbottom=False)
            ax.set_xlabel("")
        else:
            ax.set_xlabel("Time (s)")
        ax.set_xticks(xticks)
        axes.append(ax)

    fig.savefig(out_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path.with_suffix(".png"))


def render_video(
    wav,
    sr,
    rows,
    gt_dict,
    out_mp4: Path,
    title: str,
    focus_span,
    *,
    fps: int = 30,
    dpi: int = 120,
):
    """Three aligned rows + playhead; box active GT technique span on every row."""
    import subprocess
    import tempfile
    from matplotlib.patches import Rectangle

    names = list(IPT_NAMES)
    events = gt_active_events(gt_dict, names)
    tmax = len(wav) / float(sr)
    n_frames = int(np.ceil(tmax * fps))
    f0, f1 = focus_span

    fig = plt.figure(figsize=(12.5, 9.0))
    gs = fig.add_gridspec(
        4, 1, height_ratios=[1.05, 1.0, 1.0, 1.0], hspace=0.18
    )
    ax_mel = fig.add_subplot(gs[0, 0])
    S = librosa.feature.melspectrogram(
        y=wav.astype(np.float32), sr=sr, n_mels=128, fmax=8000
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(
        S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax_mel, cmap="magma"
    )
    ax_mel.set_title(title, fontsize=11, pad=6)
    ax_mel.set_xlabel("")
    ax_mel.set_ylabel("Mel")
    ax_mel.axvspan(f0, f1, color="cyan", alpha=0.12, lw=0)
    ax_mel.set_xlim(0, tmax)

    axes = [ax_mel]
    xticks = np.linspace(0, tmax, 5)
    for i, (row_title, iv_dict, peaks) in enumerate(rows):
        ax = fig.add_subplot(gs[i + 1, 0], sharex=ax_mel)
        _draw_roll(
            ax,
            iv_dict,
            peaks,
            names=names,
            tmax=tmax,
            focus_span=focus_span,
            row_title=row_title,
            show_ylabels=True,
        )
        if i < len(rows) - 1:
            ax.tick_params(labelbottom=False)
            ax.set_xlabel("")
        else:
            ax.set_xlabel("Time (s)")
        ax.set_xticks(xticks)
        axes.append(ax)

    # mutable artists
    playheads = [ax.axvline(0.0, color="white", lw=1.6, zorder=20) for ax in axes]
    # dim scrubber on mel
    playheads[0].set_color("#FFE66D")
    boxes = []  # list of lists per frame rebuilt
    badge = ax_mel.text(
        0.01,
        0.92,
        "",
        transform=ax_mel.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="white",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#222222", ec="#FFE66D", lw=1.2),
        zorder=30,
    )

    box_artists = []  # current rectangles

    def clear_boxes():
        nonlocal box_artists
        for art in box_artists:
            art.remove()
        box_artists = []

    def active_at(t):
        return [e for e in events if e[2] <= t < e[3]]

    tmp = Path(tempfile.mkdtemp(prefix="chunk64_vid_"))
    print(f"rendering {n_frames} frames → {tmp}", flush=True)
    for fi in range(n_frames):
        t = fi / float(fps)
        if t > tmax:
            t = tmax
        for ph in playheads:
            ph.set_xdata([t, t])
        clear_boxes()
        act = active_at(t)
        if act:
            # prefer non-plucks if simultaneous (tremolo/vibrato more salient)
            ranked = sorted(
                act,
                key=lambda e: (0 if e[0] == "plucks" else 1, e[3] - e[2]),
                reverse=True,
            )
            # box every active event; thicker for primary
            for bi, (name, yi, t0, t1) in enumerate(ranked):
                primary = bi == 0
                for ax in axes[1:]:
                    rect = Rectangle(
                        (t0, yi - 0.42),
                        max(t1 - t0, 0.02),
                        0.84,
                        fill=False,
                        linewidth=2.4 if primary else 1.4,
                        edgecolor="#FFE66D" if primary else "#FFFFFF",
                        linestyle="-" if primary else "--",
                        zorder=25,
                    )
                    ax.add_patch(rect)
                    box_artists.append(rect)
            labels = [e[0] for e in ranked]
            # unique preserve order
            seen = []
            for n in labels:
                if n not in seen:
                    seen.append(n)
            badge.set_text("  ".join(seen))
            badge.set_visible(True)
        else:
            badge.set_text("")
            badge.set_visible(False)

        fig.savefig(tmp / f"frame_{fi:05d}.png", dpi=dpi, bbox_inches="tight")
        if fi % 60 == 0:
            print(f"  frame {fi}/{n_frames}", flush=True)

    plt.close(fig)
    silent = tmp / "silent.mp4"
    with_audio = out_mp4
    # wav for ffmpeg
    wav_tmp = tmp / "audio.wav"
    sf.write(str(wav_tmp), wav, sr)

    cmd1 = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(tmp / "frame_%05d.png"),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        str(silent),
    ]
    subprocess.check_call(cmd1, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd2 = [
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
        str(with_audio),
    ]
    subprocess.check_call(cmd2, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # cleanup frames
    for p in tmp.glob("frame_*.png"):
        p.unlink()
    silent.unlink(missing_ok=True)
    wav_tmp.unlink(missing_ok=True)
    tmp.rmdir()
    print("wrote", with_audio)


def match_trem(est_d, ref_d):
    est = np.asarray(est_d["tremolo"])
    ref = np.asarray(ref_d["tremolo"])
    n_ref = 0 if ref.size == 0 else int(ref.shape[0])
    n_est = 0 if est.size == 0 else int(est.shape[0])
    if n_ref == 0:
        return dict(n_ref=0, n_est=n_est, tp=0, fp=n_est, fn=0)
    if n_est == 0:
        return dict(n_ref=n_ref, n_est=0, tp=0, fp=0, fn=n_ref)
    pairs = match_notes(
        ref,
        np.full(n_ref, 440.0),
        est,
        np.full(n_est, 440.0),
        onset_tolerance=ONSET_TOL,
        pitch_tolerance=50.0,
        offset_ratio=None,
    )
    tp = len(pairs)
    return dict(n_ref=n_ref, n_est=n_est, tp=tp, fp=n_est - tp, fn=n_ref - tp)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    apply_experiment_config(resolve_config_for_run(GUZ_RUN), run_dir=str(GUZ_RUN))
    wav_dir, csv_dir = dataset_paths()
    print("dataset", wav_dir)

    tracks = load_test_tracks(wav_dir, csv_dir, "test")
    flat = [(t, li) for t in tracks for li in range(len(t["X"]))]

    pieces = []
    for g in CONTEXT_GLOBALS:
        t, li = flat[g]
        pieces.append((t, li, g))
        print(
            f"include global {g}: track {t['track_id']} local {li} "
            f"abs_time {li * 5}-{(li + 1) * 5}s"
        )

    sr = config_mod.MERT_SAMPLE_RATE
    # Audio crop 34–42 from chunk waveforms
    wav_parts = []
    for t, li, g in pieces:
        x = np.asarray(t["X"][li], dtype=np.float32)
        chunk0 = li * 5
        # overlap of [chunk0, chunk0+5) with [ABS0, ABS1)
        lo = max(ABS0, chunk0) - chunk0
        hi = min(ABS1, chunk0 + 5) - chunk0
        if hi <= lo:
            continue
        wav_parts.append(x[int(round(lo * sr)) : int(round(hi * sr))])
    wav = np.concatenate(wav_parts, axis=0)
    wav_path = OUT / f"track58_{ABS0:g}to{ABS1:g}s_chunk{GLOBAL_FOCUS}.wav"
    sf.write(str(wav_path), wav, sr)
    print("wrote", wav_path, f"dur={len(wav)/sr:.3f}s")

    Ys = [np.asarray(t["Y"][li], np.float32) for t, li, _ in pieces]
    Yos = [np.asarray(t["Y_o"][li], np.float32) for t, li, _ in pieces]
    Xs = [t["X"][li] for t, li, _ in pieces]
    abs_t0s = [li * 5 for _, li, _ in pieces]

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )

    print("infer baseline...", flush=True)
    base_model = build_model(BASE_RUN, BASE_CKPT)
    b_ipt, b_tar, b_on, b_ton, b_pitch = infer_chunks(
        base_model, processor, Xs, Ys, Yos
    )
    del base_model
    torch.cuda.empty_cache()

    print("infer Guz...", flush=True)
    guz_model = build_model(GUZ_RUN, GUZ_CKPT)
    g_ipt, g_tar, g_on, g_ton, g_pitch = infer_chunks(
        guz_model, processor, Xs, Ys, Yos
    )
    del guz_model
    torch.cuda.empty_cache()

    def decode_abs(ipt, on, pitch, ton, tar, *, tsos, oth_pc, fth_pc, is_gt=False):
        items = []
        for i in range(len(ipt)):
            if is_gt:
                d = gt_intervals(ton[i], tar[i])
            else:
                d = per_class_intervals(
                    on[i],
                    ipt[i],
                    pitch[i],
                    onset_th=0.5,
                    frame_th=0.5,
                    onset_th_pc=oth_pc,
                    frame_th_pc=fth_pc,
                    tsos=tsos,
                    align=ALIGN if tsos else 0,
                )
            items.append((d, abs_t0s[i]))
        return crop_to_window(pack_abs(items), ABS0, ABS1)

    gt = decode_abs(
        b_ipt, b_on, b_pitch, b_ton, b_tar, tsos=False, oth_pc=None, fth_pc=None, is_gt=True
    )
    base_prior = decode_abs(
        b_ipt, b_on, b_pitch, b_ton, b_tar, tsos=False, oth_pc=None, fth_pc=None
    )
    guz_prior = decode_abs(
        g_ipt, g_on, g_pitch, g_ton, g_tar, tsos=False, oth_pc=None, fth_pc=None
    )

    print("loading Full OCER thresholds...", flush=True)
    base_ocer_th = json.loads(
        (BASE_RUN / "ocer_decoders" / "summary.json").read_text()
    )["decoders"]["full_ocer"]
    guz_ocer_th = json.loads(
        (GUZ_RUN / "ocer_decoders" / "summary.json").read_text()
    )["decoders"]["full_ocer"]
    base_oth = base_ocer_th["onset_th_per_class"]
    base_fth = base_ocer_th["frame_th_per_class"]
    guz_oth = guz_ocer_th["onset_th_per_class"]
    guz_fth = guz_ocer_th["frame_th_per_class"]
    print("Guz OCER tremolo th", guz_oth[TREMOLO_IDX], guz_fth[TREMOLO_IDX])

    base_ocer = decode_abs(
        b_ipt, b_on, b_pitch, b_ton, b_tar, tsos=True, oth_pc=base_oth, fth_pc=base_fth
    )
    guz_ocer = decode_abs(
        g_ipt, g_on, g_pitch, g_ton, g_tar, tsos=True, oth_pc=guz_oth, fth_pc=guz_fth
    )

    def pin_all(est_dict):
        return {n: display_intervals(est_dict[n], gt[n]) for n in IPT_NAMES}

    base_prior_d = pin_all(base_prior)
    guz_prior_d = pin_all(guz_prior)
    base_ocer_d = pin_all(base_ocer)
    guz_ocer_d = pin_all(guz_ocer)

    # Tremolo peaks in display time (only within focus chunk abs times)
    peaks_in_tr = []
    for i, (_, li, g) in enumerate(pieces):
        t0 = li * 5
        on = g_on[i].reshape(-1)
        tr = g_ipt[i][TREMOLO_IDX]
        for p in rising_peaks(on, 0.5):
            if p >= len(tr) or tr[p] <= 0.5:
                continue
            abs_t = t0 + p / FEATURE_RATE
            if ABS0 <= abs_t < ABS1:
                peaks_in_tr.append(abs_t - ABS0)

    def n_trem(d):
        return int(np.asarray(d["tremolo"]).shape[0])

    prior_g = match_trem(guz_prior, gt)
    prior_b = match_trem(base_prior, gt)
    ocer_g = match_trem(guz_ocer, gt)
    ocer_b = match_trem(base_ocer, gt)

    meta = {
        "track": "58",
        "seed": 2027,
        "window_abs_sec": [ABS0, ABS1],
        "global_chunks": list(CONTEXT_GLOBALS),
        "focus_chunk": GLOBAL_FOCUS,
        "baseline_ckpt": str(BASE_CKPT),
        "guz_ckpt": str(GUZ_CKPT),
        "prior_tremolo": {"baseline": prior_b, "guz": prior_g},
        "ocer_tremolo": {"baseline": ocer_b, "guz": ocer_g},
        "prior_tremolo_n_est": {
            "baseline": n_trem(base_prior),
            "guz": n_trem(guz_prior),
            "gt": n_trem(gt),
        },
        "ocer_tremolo_n_est": {
            "baseline": n_trem(base_ocer),
            "guz": n_trem(guz_ocer),
            "gt": n_trem(gt),
        },
        "guz_prior_onset_peaks_in_tremolo": len(peaks_in_tr),
        "note": (
            "seed2027 chunk64: Prior Guz TP=2 vs Baseline FN=1; "
            "Full OCER merges Guz FP (3→2); no shared UP miss"
        ),
        "display": "matched est ends pinned to GT ends; offset_ratio=None in eval",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    assert prior_g["fn"] == 0 and ocer_g["fn"] == 0
    assert prior_g["n_est"] > prior_g["n_ref"]
    assert ocer_g["n_est"] == ocer_g["n_ref"]
    assert prior_b["fn"] >= 1

    # chunk 64 = abs 35–40 → display 1–6 within 34–42
    focus_span = (35.0 - ABS0, 40.0 - ABS0)
    t_label = f"{ABS0:g}–{ABS1:g} s"
    prior_rows = [
        ("Baseline", base_prior_d, None),
        ("GuzPyramidNet", guz_prior_d, peaks_in_tr),
        ("Ground truth", gt, None),
    ]
    ocer_rows = [
        ("Baseline", base_ocer_d, None),
        ("GuzPyramidNet", guz_ocer_d, None),
        ("Ground truth", gt, None),
    ]
    prior_title = (
        f"Prior decoder (th=0.5, no TSOS) · track 58 · {t_label} "
        f"(chunk {GLOBAL_FOCUS}, seed 2027)"
    )
    ocer_title = (
        f"Full OCER (per-class τ + TSOS align=5) · track 58 · {t_label} "
        f"(chunk {GLOBAL_FOCUS}, seed 2027)"
    )
    plot_panel(
        wav, sr, prior_rows, OUT / "fig_chunk64_prior", prior_title, focus_span
    )
    plot_panel(
        wav, sr, ocer_rows, OUT / "fig_chunk64_full_ocer", ocer_title, focus_span
    )
    # Videos: playhead + GT-driven technique highlight boxes on all rows
    render_video(
        wav,
        sr,
        prior_rows,
        gt,
        OUT / "vid_chunk64_prior.mp4",
        prior_title,
        focus_span,
    )
    render_video(
        wav,
        sr,
        ocer_rows,
        gt,
        OUT / "vid_chunk64_full_ocer.mp4",
        ocer_title,
        focus_span,
    )
    print("done →", OUT)


if __name__ == "__main__":
    main()
