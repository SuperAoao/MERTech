#!/usr/bin/env python3
"""Rebuild failure-inspection chunk50 tremolo plot as AAAI-ready vector + PPTX.

Outputs under docs/aaai/figures/failure_chunk50_tremolo/:
  - *.svg / *.pdf  (vector; SVG can be ungrouped in PowerPoint)
  - *.pptx         (slide with vector graphic + editable callout boxes)
  - arrays.npz     (GT/pred curves for further editing)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    apply_experiment_config,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load  # noqa: E402
from metrics_ipt import IPT_NAMES  # noqa: E402
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

OUT = ROOT / "docs" / "aaai" / "figures" / "failure_chunk50_tremolo"
RUN = ROOT / "runs" / "guzheng" / "2026-06-28_fpt_onset_bypass"
CKPT = RUN / "best_e_1355"
CHUNK_IDX = 50
CLASS_IDX = 5  # tremolo
FRAME_TH = 0.3  # matches original failure plot dashed line


def _frame_f1(pred_c, tar_c, th):
    p = (pred_c > th).astype(np.uint8)
    t = (tar_c > 0.5).astype(np.uint8)
    tp = int(((p == 1) & (t == 1)).sum())
    fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def load_chunk_arrays():
    cfg = resolve_config_for_run(RUN)
    apply_experiment_config(cfg, run_dir=str(RUN))
    dataset_root = config_mod.dataset_dir()
    if not os.path.isabs(dataset_root):
        dataset_root = str(ROOT / dataset_root)
    wav_dir = os.path.join(dataset_root, "data")
    csv_dir = os.path.join(dataset_root, "labels")
    Xva, Yva, _, Yva_o, _, _ = load(wav_dir, csv_dir, ["validation"], None, None)
    if CHUNK_IDX >= len(Xva):
        raise IndexError(f"chunk {CHUNK_IDX} out of range (n={len(Xva)})")

    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS
        * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    load_sslnet_state_dict(model, CKPT)
    model.eval()

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )
    x = Xva[CHUNK_IDX]
    with torch.no_grad():
        data = (
            processor(x, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt")[
                "input_values"
            ]
            .float()
            .to(config_mod.device)
        )
        ipt, _pitch, onset = model(data)
        f_pred = torch.sigmoid(ipt.squeeze(0)).detach().cpu().numpy()
        o_pred = torch.sigmoid(onset.squeeze(0)).detach().cpu().numpy()

    tar_i = np.asarray(Yva[CHUNK_IDX], dtype=np.float32)
    tar_o = np.asarray(Yva_o[CHUNK_IDX], dtype=np.float32)
    t_len = min(tar_i.shape[-1], f_pred.shape[-1], o_pred.shape[-1], tar_o.shape[-1])
    return {
        "pred_onset": o_pred[0, :t_len].astype(np.float32),
        "gt_onset": tar_o[0, :t_len].astype(np.float32),
        "pred_ipt": f_pred[CLASS_IDX, :t_len].astype(np.float32),
        "gt_ipt": tar_i[CLASS_IDX, :t_len].astype(np.float32),
        "feature_rate": float(config_mod.FEATURE_RATE),
    }


def make_vector_figure(arr: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    fr = arr["feature_rate"]
    t = np.arange(len(arr["pred_onset"])) / fr
    ff1 = _frame_f1(arr["pred_ipt"], arr["gt_ipt"], FRAME_TH)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",  # editable text in SVG
        }
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.8), sharex=True, constrained_layout=True)
    # Panel (a) onset
    ax = axes[0]
    ax.plot(t, arr["gt_onset"], color="#4C78A8", lw=1.4, label="GT onset", zorder=3)
    ax.plot(t, arr["pred_onset"], color="#F58518", lw=1.1, alpha=0.9, label="Pred onset", zorder=2)
    ax.set_ylabel("Onset prob.")
    ax.set_ylim(-0.05, 1.15)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="upper right", frameon=False, ncol=2)
    ax.set_title(
        f"(a) Onset — validation chunk {CHUNK_IDX}, {IPT_NAMES[CLASS_IDX]} "
        f"(frame F1≈{ff1:.2f}, event F1≈0)",
        loc="left",
        fontweight="bold",
        pad=4,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b) IPT
    ax = axes[1]
    ax.fill_between(
        t,
        0,
        arr["gt_ipt"],
        color="#4C78A8",
        alpha=0.28,
        label="GT tremolo",
        linewidth=0,
    )
    ax.plot(t, arr["pred_ipt"], color="#F58518", lw=1.2, label="Pred tremolo")
    ax.axhline(FRAME_TH, color="#666666", ls="--", lw=0.9, label=f"frame thr.={FRAME_TH}")
    ax.set_ylabel("Tremolo prob.")
    ax.set_xlabel("Time (s)")
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlim(0, t[-1] if len(t) else 5)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="upper left", frameon=False, ncol=3)
    ax.set_title(
        "(b) Tremolo frame activation (strong) vs dense onset peaks (event collapse)",
        loc="left",
        fontweight="bold",
        pad=4,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    stem = OUT / "fig_failure_chunk50_tremolo"
    for ext in ("svg", "pdf", "png"):
        path = Path(str(stem) + f".{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print("wrote", path)
    plt.close(fig)
    return ff1


def make_pptx(arr: dict, ff1: float):
    """PPTX with SVG (vector) + editable text/callout boxes."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # --- Slide 1: figure ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    # Title
    box = slide.shapes.add_textbox(Inches(0.4), Inches(0.25), Inches(12.5), Inches(0.5))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = (
        f"Failure case: tremolo frame≈{ff1:.2f} but event≈0 "
        f"(val chunk {CHUNK_IDX}, fpt_onset_bypass)"
    )
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    # Prefer SVG for Office ungroup; fall back to PNG
    svg = OUT / "fig_failure_chunk50_tremolo.svg"
    png = OUT / "fig_failure_chunk50_tremolo.png"
    pic_path = png if png.exists() else svg
    slide.shapes.add_picture(str(pic_path), Inches(0.5), Inches(0.9), width=Inches(12.3))

    note = slide.shapes.add_textbox(Inches(0.4), Inches(6.7), Inches(12.5), Inches(0.55))
    tf = note.text_frame
    p = tf.paragraphs[0]
    p.text = (
        "Editable vector source: fig_failure_chunk50_tremolo.svg "
        "(Insert → Pictures → This Device → Ungroup in PowerPoint). "
        "Also PDF for LaTeX."
    )
    p.font.size = Pt(11)
    p.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # --- Slide 2: editable schematic composition kit ---
    slide2 = prs.slides.add_slide(prs.slide_layouts[6])
    title = slide2.shapes.add_textbox(Inches(0.4), Inches(0.25), Inches(12.5), Inches(0.45))
    p = title.text_frame.paragraphs[0]
    p.text = "Editable composition kit (native PPT shapes — rearrange freely)"
    p.font.size = Pt(18)
    p.font.bold = True

    def add_label(slide, left, top, w, h, text, size=12, bold=False, color=RGBColor(0x22, 0x22, 0x22)):
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
        pp = tb.text_frame.paragraphs[0]
        pp.text = text
        pp.font.size = Pt(size)
        pp.font.bold = bold
        pp.font.color.rgb = color
        return tb

    def add_rect(slide, left, top, w, h, fill, line=None):
        sh = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h)
        )
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        if line is None:
            sh.line.fill.background()
        else:
            sh.line.color.rgb = line
        return sh

    # Timeline base
    add_label(slide2, 0.5, 1.0, 4, 0.35, "Time →", size=14, bold=True)
    add_rect(slide2, 0.5, 1.5, 12.0, 0.08, RGBColor(0x88, 0x88, 0x88))

    # GT tremolo band
    add_rect(slide2, 5.5, 2.0, 6.5, 0.55, RGBColor(0xB8, 0xD4, 0xE8), RGBColor(0x4C, 0x78, 0xA8))
    add_label(slide2, 5.6, 2.1, 4, 0.35, "GT tremolo span (continuous)", size=12, bold=True)

    # Onset spikes GT (sparse)
    for x in (0.8, 3.0, 4.2, 5.4):
        add_rect(slide2, x, 2.9, 0.12, 0.9, RGBColor(0x4C, 0x78, 0xA8))
    add_label(slide2, 0.5, 3.9, 5, 0.3, "GT onset (sparse, outside / at start)", size=11)

    # Pred onset dense region
    for i in range(28):
        x = 5.5 + i * 0.22
        h = 0.35 + (i % 5) * 0.12
        add_rect(slide2, x, 4.3 + (0.9 - h), 0.1, h, RGBColor(0xF5, 0x85, 0x18))
    add_label(
        slide2,
        5.5,
        5.4,
        7,
        0.35,
        "Pred onset peaks inside tremolo (over-segmentation → event F1≈0)",
        size=12,
        bold=True,
        color=RGBColor(0xC4, 0x5C, 0x00),
    )

    # Callout boxes
    callouts = [
        (0.5, 6.0, 4.0, "Frame F1 high: tremolo channel matches GT"),
        (4.7, 6.0, 4.0, "Event F1≈0: shared onset splits one tremolo"),
        (9.0, 6.0, 3.8, "Fix: TSOS / onset bypass FPT"),
    ]
    for left, top, w, text in callouts:
        sh = add_rect(slide2, left, top, w, 0.85, RGBColor(0xF7, 0xF7, 0xF7), RGBColor(0xAA, 0xAA, 0xAA))
        tb = slide2.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.15), Inches(w - 0.2), Inches(0.6))
        pp = tb.text_frame.paragraphs[0]
        pp.text = text
        pp.font.size = Pt(12)
        pp.alignment = PP_ALIGN.LEFT

    out_pptx = OUT / "fig_failure_chunk50_tremolo.pptx"
    prs.save(str(out_pptx))
    print("wrote", out_pptx)


def main():
    print("Loading chunk + running inference...")
    arr = load_chunk_arrays()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "arrays.npz",
        pred_onset=arr["pred_onset"],
        gt_onset=arr["gt_onset"],
        pred_ipt=arr["pred_ipt"],
        gt_ipt=arr["gt_ipt"],
        feature_rate=arr["feature_rate"],
    )
    print("wrote", OUT / "arrays.npz")
    ff1 = make_vector_figure(arr)
    make_pptx(arr, ff1)
    print("done. frame_f1=", ff1)


if __name__ == "__main__":
    main()
