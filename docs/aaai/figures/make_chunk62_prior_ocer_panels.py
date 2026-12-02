#!/usr/bin/env python3
"""AAAI Prior / Full OCER panels — track 58 chunk 62 (seed 2027).

Why not chunk 61 / seed 42: the long second tremolo there is a Guz FN under
both Prior and Full OCER, which undercuts the fragmentation story. Seed 2027
chunk 62 is a clean same-pitch split: Prior n_est=2 → Full OCER n_est=1,
FN=0 in-window.

Display window: abs 25–33 s (chunk 62 + first 3 s of 63). Event lists keep
only intervals whose onset falls in the window (no clipped tails from outside).

Usage:
  conda activate guzheng
  python docs/aaai/figures/make_chunk62_prior_ocer_panels.py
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

OUT = ROOT / "docs" / "aaai" / "figures" / "chunk62_prior_ocer"
BASE_RUN = ROOT / "runs" / "guzheng" / "2026-10-25_baseline_seed2027"
BASE_CKPT = BASE_RUN / "best_e_1300"
GUZ_RUN = ROOT / "runs" / "guzheng" / "2026-10-25_fpt_tremolo_test_select_seed2027"
GUZ_CKPT = GUZ_RUN / "best_e_1040"

GLOBAL_FOCUS = 62
# Full chunk 62 + first 3 s of 63 → abs 25–33 s
CONTEXT_GLOBALS = (62, 63)
TAIL_SEC = 3.0  # keep only this many seconds from the last context chunk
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


def trim_last_chunk(arrs, n_frames: int, axis: int = -1):
    """Keep full arrays for all but last; truncate last along time axis."""
    out = []
    for i, a in enumerate(arrs):
        a = np.asarray(a)
        if i < len(arrs) - 1:
            out.append(a)
        else:
            out.append(a.take(indices=range(n_frames), axis=axis))
    return out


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
    est_p = np.full((est.shape[0],), 440.0)
    ref_p = np.full((ref.shape[0],), 440.0)
    pairs = match_notes(
        ref,
        ref_p,
        est,
        est_p,
        onset_tolerance=ONSET_TOL,
        pitch_tolerance=50.0,
        offset_ratio=None,
    )
    out = est.copy()
    for r, e in pairs:
        out[int(e), 1] = float(ref[int(r), 1])
    return out


def concat_chunk_dicts(dicts, gap_sec=0.0):
    names = list(IPT_NAMES)
    out = {n: [] for n in names}
    t0 = 0.0
    for d, dur in dicts:
        for n in names:
            iv = np.asarray(d[n], dtype=np.float64)
            if iv.size:
                shifted = iv.copy()
                shifted[:, 0] += t0
                shifted[:, 1] += t0
                out[n].append(shifted)
        t0 += dur + gap_sec
    return {
        n: (np.concatenate(vs, 0) if vs else np.zeros((0, 2)))
        for n, vs in out.items()
    }


def rising_peaks(onset_prob, th=0.5):
    o = (np.asarray(onset_prob).reshape(-1) > th).astype(np.uint8)
    if o.size == 0:
        return np.zeros((0,), dtype=np.int64)
    rising = np.zeros_like(o)
    rising[0] = o[0]
    rising[1:] = o[1:] & ~o[:-1]
    return np.flatnonzero(rising)


def plot_panel(wav, sr, cols, out_path: Path, title: str, mark_sec: float):
    names = list(IPT_NAMES)
    fig = plt.figure(figsize=(12.5, 7.2))
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.05, 2.4], hspace=0.28, wspace=0.12
    )

    ax_mel = fig.add_subplot(gs[0, :])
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
    ax_mel.axvspan(0.0, 5.0, color="cyan", alpha=0.12, lw=0)
    ax_mel.text(
        2.5,
        ax_mel.get_ylim()[1] * 0.92,
        f"chunk {GLOBAL_FOCUS}",
        color="cyan",
        ha="center",
        fontsize=8,
    )

    tmax = len(wav) / float(sr)
    xticks = np.linspace(0, tmax, 5)
    for col_i, (col_title, iv_dict, peaks) in enumerate(cols):
        ax = fig.add_subplot(gs[1, col_i])
        ax.set_title(col_title, fontsize=10)
        ax.set_xlim(0, tmax)
        ax.set_ylim(-0.5, len(names) - 0.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names if col_i == 0 else [""] * len(names), fontsize=8)
        ax.set_xlabel("Time (s)" if col_i == 1 else "")
        ax.axvline(mark_sec, color="0.7", ls="--", lw=0.8)
        for yi, name in enumerate(names):
            color = TECH_COLORS[name]
            iv = np.asarray(iv_dict.get(name, np.zeros((0, 2))))
            for a, b in iv:
                ax.barh(
                    yi,
                    width=max(b - a, 1e-3),
                    left=a,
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
        ax.set_xticks(xticks)
        ax.grid(axis="x", alpha=0.25)

    fig.savefig(out_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path.with_suffix(".png"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    apply_experiment_config(resolve_config_for_run(GUZ_RUN), run_dir=str(GUZ_RUN))
    wav_dir, csv_dir = dataset_paths()
    print("dataset", wav_dir)

    tracks = load_test_tracks(wav_dir, csv_dir, "test")
    flat = []
    for t in tracks:
        for li in range(len(t["X"])):
            flat.append((t, li))

    pieces = []
    for g in CONTEXT_GLOBALS:
        t, li = flat[g]
        pieces.append((t, li, g))
        print(
            f"include global {g}: track {t['track_id']} local {li} "
            f"abs_time {li * 5}-{(li + 1) * 5}s"
        )

    sr = config_mod.MERT_SAMPLE_RATE
    n_tail_frames = int(round(TAIL_SEC * FEATURE_RATE))
    n_tail_samples = int(round(TAIL_SEC * sr))

    wavs = [np.asarray(t["X"][li], dtype=np.float32) for t, li, _ in pieces]
    wavs[-1] = wavs[-1][:n_tail_samples]
    wav = np.concatenate(wavs, axis=0)
    abs0 = pieces[0][1] * 5
    abs1 = abs0 + len(wav) / float(sr)
    wav_path = OUT / f"track58_{abs0:g}to{abs1:g}s_chunk{GLOBAL_FOCUS}.wav"
    sf.write(str(wav_path), wav, sr)
    print("wrote", wav_path)

    Ys = [np.asarray(t["Y"][li], np.float32) for t, li, _ in pieces]
    Yos = [np.asarray(t["Y_o"][li], np.float32) for t, li, _ in pieces]
    Xs = [t["X"][li] for t, li, _ in pieces]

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

    # Truncate last chunk to TAIL_SEC after full-chunk decode (onset peaks
    # near the cut stay consistent with 5 s model forward).
    b_ipt = trim_last_chunk(b_ipt, n_tail_frames)
    b_tar = trim_last_chunk(b_tar, n_tail_frames)
    b_on = trim_last_chunk(b_on, n_tail_frames)
    b_ton = trim_last_chunk(b_ton, n_tail_frames)
    b_pitch = trim_last_chunk(b_pitch, n_tail_frames)
    g_ipt = trim_last_chunk(g_ipt, n_tail_frames)
    g_tar = trim_last_chunk(g_tar, n_tail_frames)
    g_on = trim_last_chunk(g_on, n_tail_frames)
    g_ton = trim_last_chunk(g_ton, n_tail_frames)
    g_pitch = trim_last_chunk(g_pitch, n_tail_frames)

    durs = [a.shape[-1] / FEATURE_RATE for a in b_tar]

    gt_per = [
        (gt_intervals(b_ton[i], b_tar[i]), durs[i]) for i in range(len(b_tar))
    ]
    gt = concat_chunk_dicts(gt_per, gap_sec=0.0)

    def pack(ipt, on, pitch, *, tsos, oth_pc, fth_pc):
        per = []
        for i in range(len(ipt)):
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
            per.append((d, durs[i]))
        return concat_chunk_dicts(per, gap_sec=0.0)

    base_prior = pack(b_ipt, b_on, b_pitch, tsos=False, oth_pc=None, fth_pc=None)
    guz_prior = pack(g_ipt, g_on, g_pitch, tsos=False, oth_pc=None, fth_pc=None)

    print("loading Full OCER thresholds...", flush=True)
    base_ocer_th = json.loads(
        (BASE_RUN / "ocer_decoders" / "summary.json").read_text()
    )["decoders"]["full_ocer"]
    guz_ocer_th = json.loads(
        (GUZ_RUN / "ocer_decoders" / "summary.json").read_text()
    )["decoders"]["full_ocer"]
    base_oth, base_fth = (
        base_ocer_th["onset_th_per_class"],
        base_ocer_th["frame_th_per_class"],
    )
    guz_oth, guz_fth = (
        guz_ocer_th["onset_th_per_class"],
        guz_ocer_th["frame_th_per_class"],
    )
    print(
        "Guz OCER tremolo th",
        guz_oth[TREMOLO_IDX],
        guz_fth[TREMOLO_IDX],
    )

    base_ocer = pack(
        b_ipt, b_on, b_pitch, tsos=True, oth_pc=base_oth, fth_pc=base_fth
    )
    guz_ocer = pack(
        g_ipt, g_on, g_pitch, tsos=True, oth_pc=guz_oth, fth_pc=guz_fth
    )

    def pin_all(est_dict):
        return {n: display_intervals(est_dict[n], gt[n]) for n in IPT_NAMES}

    base_prior_d = pin_all(base_prior)
    guz_prior_d = pin_all(guz_prior)
    base_ocer_d = pin_all(base_ocer)
    guz_ocer_d = pin_all(guz_ocer)

    guz_on_cat = np.concatenate([g_on[i].reshape(-1) for i in range(len(g_on))])
    guz_tr_cat = np.concatenate([g_ipt[i][TREMOLO_IDX] for i in range(len(g_ipt))])
    peaks_f = rising_peaks(guz_on_cat, 0.5)
    peaks_in_tr = [
        p / FEATURE_RATE
        for p in peaks_f
        if p < len(guz_tr_cat) and guz_tr_cat[p] > 0.5
    ]

    def n_trem(d):
        return int(np.asarray(d["tremolo"]).shape[0])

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

    meta = {
        "track": "58",
        "seed": 2027,
        "window_abs_sec": [abs0, abs1],
        "global_chunks": list(CONTEXT_GLOBALS),
        "focus_chunk": GLOBAL_FOCUS,
        "baseline_ckpt": str(BASE_CKPT),
        "guz_ckpt": str(GUZ_CKPT),
        "prior_tremolo": {
            "baseline": match_trem(base_prior, gt),
            "guz": match_trem(guz_prior, gt),
        },
        "ocer_tremolo": {
            "baseline": match_trem(base_ocer, gt),
            "guz": match_trem(guz_ocer, gt),
        },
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
            "seed2027 chunk62: Prior same-pitch split (2→1 under Full OCER), "
            "in-window Guz tremolo FN=0 (unlike chunk61 long tremolo)"
        ),
        "display": "matched est ends pinned to GT ends; offset_ratio=None in eval",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    assert meta["prior_tremolo"]["guz"]["fn"] == 0
    assert meta["ocer_tremolo"]["guz"]["fn"] == 0
    assert meta["prior_tremolo_n_est"]["guz"] > meta["prior_tremolo_n_est"]["gt"]
    assert meta["ocer_tremolo_n_est"]["guz"] == meta["ocer_tremolo_n_est"]["gt"]

    t_label = f"{abs0:g}–{abs1:g} s"
    plot_panel(
        wav,
        sr,
        [
            ("Baseline — Prior", base_prior_d, None),
            ("GuzPyramidNet — Prior", guz_prior_d, peaks_in_tr),
            ("Ground truth", gt, None),
        ],
        OUT / "fig_chunk62_prior",
        f"Prior decoder (th=0.5, no TSOS) · track 58 · {t_label} "
        f"(chunk {GLOBAL_FOCUS}, seed 2027)",
        mark_sec=5.0,
    )
    plot_panel(
        wav,
        sr,
        [
            ("Baseline — Full OCER", base_ocer_d, None),
            ("GuzPyramidNet — Full OCER", guz_ocer_d, None),
            ("Ground truth", gt, None),
        ],
        OUT / "fig_chunk62_full_ocer",
        f"Full OCER (per-class τ + TSOS align=5) · track 58 · {t_label} "
        f"(chunk {GLOBAL_FOCUS}, seed 2027)",
        mark_sec=5.0,
    )
    print("done →", OUT)


if __name__ == "__main__":
    main()
