#!/usr/bin/env python3
"""Two AAAI panels for test chunk 61 (track 58, 20–25 s) + 5 s context.

Fig A — Prior decoder (th=0.5, no TSOS): Baseline | Guz | GT
Fig B — Full OCER: same layout

Display convention: matched estimate intervals are drawn as
[pred_onset, gt_offset) so ends match labels (offset unused in eval);
unmatched FP keep model ends.

Also exports a 10 s wav: chunks 60–61 (15–25 s) covering vibrato + the
chunk-61 tremolo region.

Usage:
  conda activate guzheng
  python docs/aaai/figures/make_chunk61_prior_ocer_panels.py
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
from load_data import load, load_test_tracks  # noqa: E402
from metrics_ipt import (  # noqa: E402
    FEATURE_RATE,
    IPT_NAMES,
    TREMOLO_IDX,
    events_from_shared_onset,
    onset_for_class_event_extraction,
    sweep_thresholds_per_class,
)
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

OUT = ROOT / "docs" / "aaai" / "figures" / "chunk61_prior_ocer"
BASE_RUN = ROOT / "runs" / "guzheng" / "2026-05-21_baseline"
BASE_CKPT = BASE_RUN / "best_e_2225"
GUZ_RUN = ROOT / "runs" / "guzheng" / "2026-07-22_fpt_tremolo_test_select"
GUZ_CKPT = GUZ_RUN / "best_e_1050"

# Global test chunk 61 = track 58 local 4. Use 60–61 for 10 s audio/plot.
GLOBAL_FOCUS = 61
CONTEXT_GLOBALS = (60, 61)  # 15–25 s on track 58
ALIGN = 5
PITCH_TH = 0.5
ONSET_TOL = 0.05

# Soft tech colors (rows top→bottom)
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
    """Return dict class_name -> (N,2) intervals in seconds (chunk-local)."""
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
    """Pin matched estimate ends to GT ends; keep unmatched FP as-is."""
    if est.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if ref.size == 0:
        return est.copy()
    # dummy pitches (class already separated)
    est_p = np.full((est.shape[0],), 440.0)
    ref_p = np.full((ref.shape[0],), 440.0)
    matched = match_notes(
        ref,
        ref_p,
        est,
        est_p,
        onset_tolerance=ONSET_TOL,
        pitch_tolerance=0.1,
        offset_ratio=None,
    )
    # mir_eval returns (matching indices) — handle versions
    if isinstance(matched, tuple) and len(matched) == 2:
        ref_idx, est_idx = matched
    else:
        # older API returns matching matrix-like; fall back
        return est.copy()
    out = est.copy()
    for r, e in zip(np.asarray(ref_idx).ravel(), np.asarray(est_idx).ravel()):
        out[int(e), 1] = float(ref[int(r), 1])
    return out


def concat_chunk_dicts(dicts, gap_sec=0.0):
    """Concatenate per-chunk interval dicts with time offsets (no eval gap)."""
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


def plot_panel(
    wav,
    sr,
    cols,  # list of (title, intervals_dict, optional peak_times)
    out_path: Path,
    title: str,
    t_abs0: float,
):
    names = list(IPT_NAMES)
    n_rows = 1 + 1  # mel + one shared piano-roll area with 3 columns
    fig = plt.figure(figsize=(12.5, 7.2))
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.05, 2.4], hspace=0.28, wspace=0.12
    )

    # Mel across full width
    ax_mel = fig.add_subplot(gs[0, :])
    S = librosa.feature.melspectrogram(
        y=wav.astype(np.float32), sr=sr, n_mels=128, fmax=8000
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(
        S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax_mel, cmap="magma"
    )
    ax_mel.set_title(title, fontsize=11, pad=6)
    ax_mel.set_xlabel("")
    ax_mel.set_ylabel("Mel")
    # mark chunk-61 region (second 5 s of the 10 s clip)
    ax_mel.axvspan(5.0, 10.0, color="cyan", alpha=0.12, lw=0)
    ax_mel.text(
        7.5,
        ax_mel.get_ylim()[1] * 0.92,
        "chunk 61",
        color="cyan",
        ha="center",
        fontsize=8,
    )

    tmax = len(wav) / float(sr)
    for col_i, (col_title, iv_dict, peaks) in enumerate(cols):
        ax = fig.add_subplot(gs[1, col_i])
        ax.set_title(col_title, fontsize=10)
        ax.set_xlim(0, tmax)
        ax.set_ylim(-0.5, len(names) - 0.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names if col_i == 0 else [""] * len(names), fontsize=8)
        ax.set_xlabel("Time (s)" if col_i == 1 else "")
        ax.axvline(5.0, color="0.7", ls="--", lw=0.8)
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
            # onset peaks (tremolo row only) to show fragmentation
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
        ax.set_xticks([0, 2.5, 5, 7.5, 10])
        ax.grid(axis="x", alpha=0.25)

    fig.savefig(out_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path.with_suffix(".png"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wav_dir, csv_dir = dataset_paths()
    print("dataset", wav_dir)

    tracks = load_test_tracks(wav_dir, csv_dir, "test")
    # flatten index → (track, local)
    flat = []
    for t in tracks:
        for li in range(len(t["X"])):
            flat.append((t, li))
    assert GLOBAL_FOCUS < len(flat)

    # Build 10 s window from CONTEXT_GLOBALS
    pieces = []
    for g in CONTEXT_GLOBALS:
        t, li = flat[g]
        pieces.append((t, li, g))
        print(
            f"include global {g}: track {t['track_id']} local {li} "
            f"abs_time {li * 5}-{(li + 1) * 5}s"
        )

    # Concatenate waveforms (pad to 5 s each already)
    wavs = [np.asarray(t["X"][li], dtype=np.float32) for t, li, _ in pieces]
    wav = np.concatenate(wavs, axis=0)
    sr = config_mod.MERT_SAMPLE_RATE
    wav_path = OUT / "track58_15to25s_chunk60_61.wav"
    sf.write(str(wav_path), wav, sr)
    print("wrote", wav_path)

    # Labels / onsets for window
    Ys = [np.asarray(t["Y"][li], np.float32) for t, li, _ in pieces]
    Yos = [np.asarray(t["Y_o"][li], np.float32) for t, li, _ in pieces]
    Xs = [t["X"][li] for t, li, _ in pieces]

    # --- Infer both models on the window chunks ---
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
    # restore Guz config (build_model applies run config)
    guz_model = build_model(GUZ_RUN, GUZ_CKPT)
    g_ipt, g_tar, g_on, g_ton, g_pitch = infer_chunks(
        guz_model, processor, Xs, Ys, Yos
    )
    del guz_model
    torch.cuda.empty_cache()

    # GT from either (same labels)
    gt_per = [
        (gt_intervals(b_ton[i], b_tar[i]), b_tar[i].shape[-1] / FEATURE_RATE)
        for i in range(len(b_tar))
    ]
    gt = concat_chunk_dicts(gt_per, gap_sec=0.0)

    # Prior intervals
    def pack_prior(ipt, on, pitch):
        per = []
        for i in range(len(ipt)):
            d = per_class_intervals(
                on[i],
                ipt[i],
                pitch[i],
                onset_th=0.5,
                frame_th=0.5,
                onset_th_pc=None,
                frame_th_pc=None,
                tsos=False,
                align=0,
            )
            per.append((d, ipt[i].shape[-1] / FEATURE_RATE))
        return concat_chunk_dicts(per, gap_sec=0.0)

    base_prior = pack_prior(b_ipt, b_on, b_pitch)
    guz_prior = pack_prior(g_ipt, g_on, g_pitch)

    # Full OCER thresholds
    print("loading / computing Full OCER thresholds...", flush=True)
    base_sum = BASE_RUN / "ocer_decoders" / "summary.json"
    base_ocer_th = json.loads(base_sum.read_text())["decoders"]["full_ocer"]
    base_oth = base_ocer_th["onset_th_per_class"]
    base_fth = base_ocer_th["frame_th_per_class"]

    # Guz: paper uses calib=test; sweep on full test is heavy — sweep on
    # validation with TSOS for a fair decode, then apply to window.
    # Prefer existing if present; else compute on val.
    guz_sum = GUZ_RUN / "ocer_decoders" / "summary.json"
    if guz_sum.exists():
        guz_ocer_th = json.loads(guz_sum.read_text())["decoders"]["full_ocer"]
        guz_oth = guz_ocer_th["onset_th_per_class"]
        guz_fth = guz_ocer_th["frame_th_per_class"]
        print("loaded Guz OCER th from summary")
    else:
        print("sweep Guz Full OCER thresholds on validation (TSOS on)...", flush=True)
        apply_experiment_config(
            resolve_config_for_run(GUZ_RUN), run_dir=str(GUZ_RUN)
        )
        Xva, Yva, _, Yva_o, _, _ = load(wav_dir, csv_dir, ["validation"], None, None)
        guz_model = build_model(GUZ_RUN, GUZ_CKPT)
        processor = Wav2Vec2FeatureExtractor.from_pretrained(
            config_mod.URL, trust_remote_code=True
        )
        va = infer_chunks(guz_model, processor, Xva, Yva, Yva_o)
        del guz_model
        torch.cuda.empty_cache()
        sweep = sweep_thresholds_per_class(
            va[0],
            va[1],
            va[2],
            va[3],
            pred_pitch_chunks=va[4],
            tremolo_onset_suppress=True,
            tremolo_onset_suppress_pitch_th=PITCH_TH,
            tremolo_onset_suppress_align_lookback=ALIGN,
        )
        guz_oth = sweep["onset_th_per_class"]
        guz_fth = sweep["frame_th_per_class"]
        print(
            "Guz OCER tremolo th",
            guz_oth[TREMOLO_IDX],
            guz_fth[TREMOLO_IDX],
            "event",
            sweep["event_f1_per_class"][TREMOLO_IDX],
        )

    def pack_ocer(ipt, on, pitch, oth, fth):
        per = []
        for i in range(len(ipt)):
            d = per_class_intervals(
                on[i],
                ipt[i],
                pitch[i],
                onset_th=0.5,
                frame_th=0.5,
                onset_th_pc=oth,
                frame_th_pc=fth,
                tsos=True,
                align=ALIGN,
            )
            per.append((d, ipt[i].shape[-1] / FEATURE_RATE))
        return concat_chunk_dicts(per, gap_sec=0.0)

    base_ocer = pack_ocer(b_ipt, b_on, b_pitch, base_oth, base_fth)
    guz_ocer = pack_ocer(g_ipt, g_on, g_pitch, guz_oth, guz_fth)

    # Pin ends to GT for display
    def pin_all(est_dict):
        return {
            n: display_intervals(est_dict[n], gt[n]) for n in IPT_NAMES
        }

    base_prior_d = pin_all(base_prior)
    guz_prior_d = pin_all(guz_prior)
    base_ocer_d = pin_all(base_ocer)
    guz_ocer_d = pin_all(guz_ocer)

    # Peak times for tremolo fragmentation cues (Prior only, Guz)
    # Use raw onset on concatenated window with Guz prior onset
    guz_on_cat = np.concatenate([g_on[i].reshape(-1) for i in range(len(g_on))])
    guz_tr_cat = np.concatenate([g_ipt[i][TREMOLO_IDX] for i in range(len(g_ipt))])
    peaks_f = rising_peaks(guz_on_cat, 0.5)
    # only peaks inside predicted tremolo (Prior)
    peaks_in_tr = [
        p / FEATURE_RATE
        for p in peaks_f
        if p < len(guz_tr_cat) and guz_tr_cat[p] > 0.5
    ]

    # Counts for caption / meta
    def n_trem(d):
        return int(np.asarray(d["tremolo"]).shape[0])

    meta = {
        "track": "58",
        "window_abs_sec": [15, 25],
        "global_chunks": list(CONTEXT_GLOBALS),
        "focus_chunk": GLOBAL_FOCUS,
        "baseline_ckpt": str(BASE_CKPT),
        "guz_ckpt": str(GUZ_CKPT),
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
        "display": "matched est ends pinned to GT ends; offset_ratio=None in eval",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    plot_panel(
        wav,
        sr,
        [
            ("Baseline — Prior", base_prior_d, None),
            ("GuzPyramidNet — Prior", guz_prior_d, peaks_in_tr),
            ("Ground truth", gt, None),
        ],
        OUT / "fig_chunk61_prior",
        "Prior decoder (th=0.5, no TSOS) · track 58 · 15–25 s (chunk 61 = 20–25 s)",
        t_abs0=15.0,
    )
    plot_panel(
        wav,
        sr,
        [
            ("Baseline — Full OCER", base_ocer_d, None),
            ("GuzPyramidNet — Full OCER", guz_ocer_d, None),
            ("Ground truth", gt, None),
        ],
        OUT / "fig_chunk61_full_ocer",
        "Full OCER (per-class τ + TSOS align=5) · track 58 · 15–25 s (chunk 61 = 20–25 s)",
        t_abs0=15.0,
    )
    print("done →", OUT)


if __name__ == "__main__":
    main()
