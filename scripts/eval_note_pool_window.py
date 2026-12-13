#!/usr/bin/env python
"""Offline check: cap the NoteHead pooling window (no retraining).

NoteHead pools each note segment [onset_k, onset_{k+1}). This script caps the
pooling window to the first `cap` frames after the onset, i.e. pools over
[onset_k, min(onset_{k+1}, onset_k + cap)), while the note logit is still
broadcast over the full segment and log(duration) still uses the full segment
length. Everything else (checkpoint, thresholds, decode) is unchanged.

The head was trained on full segments, so this only tests whether the
evidence near the onset is enough and whether long segments hurt; a retrained
capped head could behave differently.

  python scripts/eval_note_pool_window.py --run runs/guzheng/<protocol>/<run> \
      [--caps none,8,15,23,38,75] [--splits validation,test] [--huqin]

Caps are in frames (75 Hz: 8 ~ 0.1 s, 15 ~ 0.2 s, 23 ~ 0.3 s, 38 ~ 0.5 s, 75 = 1 s).
Writes experiments/analysis/note_pool_window/<run>__<ckpt>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_config import (  # noqa: E402
    apply_experiment_config,
    find_best_checkpoint,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load  # noqa: E402
from metrics_ipt import IPT_NAMES, evaluate_ipt_chunks  # noqa: E402
import model as model_mod  # noqa: E402
from model import NoteHead, SSLNet, gather_segments  # noqa: E402
import config as config_mod  # noqa: E402

OUT_DIR = ROOT / "experiments" / "analysis" / "note_pool_window"


def capped_forward(self, x, segs):
    """NoteHead.forward with pooling restricted to the first self._pool_cap frames."""
    cap = getattr(self, "_pool_cap", None)
    b_size, t_len, _ = x.shape
    c = self.num_classes
    if segs.shape[0] == 0:
        return x.new_zeros((0, c)), x.new_zeros((b_size, c, t_len)), None
    pool_segs = segs.clone()
    if cap is not None:
        pool_segs[:, 2] = torch.minimum(segs[:, 2], segs[:, 1] + int(cap))
    h = self.proj(x)
    hs, mask = gather_segments(h, pool_segs)
    score = self.att_v(torch.tanh(self.att_w(hs))).squeeze(-1)
    score = score.masked_fill(~mask, float("-inf"))
    att = torch.softmax(score, dim=1)
    pooled_att = (att.unsqueeze(-1) * hs).sum(1)
    m = mask.unsqueeze(-1).to(hs.dtype)
    pool_lens = mask.sum(1, keepdim=True).clamp(min=1).to(hs.dtype)
    pooled_mean = (hs * m).sum(1) / pool_lens
    pooled_max = hs.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
    full_lens = (segs[:, 2] - segs[:, 1]).clamp(min=1).to(hs.dtype).unsqueeze(-1)
    feat = torch.cat([pooled_att, pooled_mean, pooled_max, torch.log(full_lens)], dim=-1)
    note_logits = self.classifier(feat)
    seg_of_frame = torch.full((b_size * t_len,), segs.shape[0], dtype=torch.long, device=x.device)
    for i in range(segs.shape[0]):
        b, s, e = (int(v) for v in segs[i])
        if self.broadcast == "onset":
            e = min(e, s + self.onset_span)
        seg_of_frame[b * t_len + s: b * t_len + e] = i
    table = torch.cat([note_logits, note_logits.new_zeros((1, c))], dim=0)
    frame_note = table[seg_of_frame].reshape(b_size, t_len, c).transpose(1, 2)
    return note_logits, frame_note, att


NoteHead.forward = capped_forward


def build_model(run_dir: Path, ckpt: Path):
    cfg = resolve_config_for_run(run_dir)
    apply_experiment_config(cfg, run_dir=str(run_dir))
    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    load_sslnet_state_dict(model, ckpt)
    model.eval()
    if model.note_head is None:
        raise SystemExit(f"{run_dir} has no note head")
    return model


def run_chunks(model, proc, xs, t_lens):
    p_ipt, p_on = [], []
    with torch.no_grad():
        for x, t in zip(xs, t_lens):
            data = proc(x, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt")["input_values"].float().to(config_mod.device)
            ipt, _, onset = model(data)
            p_ipt.append(torch.sigmoid(ipt.squeeze(0)).cpu().numpy()[:, :t])
            p_on.append(torch.sigmoid(onset.squeeze(0)).cpu().numpy()[:, :t])
    return p_ipt, p_on


def per_class(d):
    v = d["per_class_f1"]
    return {k: float(x) for k, x in v.items()} if isinstance(v, dict) else {IPT_NAMES[i]: float(x) for i, x in enumerate(v)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--caps", default="none,8,15,23,38,75")
    ap.add_argument("--splits", default="validation,test")
    ap.add_argument("--huqin", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    ckpt = Path(find_best_checkpoint(str(run_dir)))
    name = run_dir.relative_to(ROOT / "runs").as_posix().replace("/", "__")
    model = build_model(run_dir, ckpt)
    proc = Wav2Vec2FeatureExtractor.from_pretrained(config_mod.URL, trust_remote_code=True)
    on_th, fr_th = float(config_mod.EVAL_ONSET_THRESHOLD), float(config_mod.EVAL_FRAME_THRESHOLD)
    caps = [None if c == "none" else int(c) for c in args.caps.split(",")]

    data = {}
    root = Path(config_mod.dataset_dir())
    for sp in args.splits.split(","):
        X, Y, _, Y_o, _, _ = load(str(root / "data"), str(root / "labels"), [sp], None, None)
        data[sp] = (X, [np.asarray(y, np.float32) for y in Y], [np.asarray(o, np.float32) for o in Y_o])
    if args.huqin:
        import eval_huqin_zeroshot as H
        items = H.load_huqin(H.OUT_DIR / "cache" / "huqin_data.pt")
        hch = H.chunks(items)

    res = {"run": str(run_dir), "checkpoint": ckpt.name, "caps_frames": [c for c in caps], "results": {}}
    for cap in caps:
        model.note_head._pool_cap = cap
        key = "none" if cap is None else str(cap)
        res["results"][key] = {}
        line = [f"cap={key:>4s}"]
        for sp, (X, Y, Yo) in data.items():
            p_ipt, p_on = run_chunks(model, proc, X, [y.shape[-1] for y in Y])
            r = evaluate_ipt_chunks(p_ipt, Y, p_on, Yo, onset_th=on_th, frame_th=fr_th)
            res["results"][key][sp] = {
                "frame_micro": float(r["frame"]["micro_f1"]), "frame_macro": float(r["frame"]["macro_f1"]),
                "event_micro": float(r["event"]["micro_f1"]), "event_macro": float(r["event"]["macro_f1"]),
                "event_per_class": per_class(r["event"]), "frame_per_class": per_class(r["frame"]),
            }
            e = res["results"][key][sp]
            line.append(f"{sp[:4]} fMI {e['frame_micro']*100:.1f} fMA {e['frame_macro']*100:.1f} "
                        f"eMI {e['event_micro']*100:.1f} eMA {e['event_macro']*100:.1f}")
        if args.huqin:
            p_ipt, p_on = run_chunks(model, proc, [c["x"] for c in hch], [c["ipt"].shape[1] for c in hch])
            idx = list(range(len(hch)))
            fr = H.frame_f1(p_ipt, hch, idx, fr_th)
            ev = H.event_f1(p_ipt, p_on, hch, idx, on_th, fr_th)
            sg = H.segment_f1(p_ipt, hch, items, fr_th)
            res["results"][key]["huqin"] = {"frame": fr, "event": ev, "segment": sg,
                                            "frame_MA3": H.ma3(fr), "event_MA3": H.ma3(ev), "segment_MA3": H.ma3(sg)}
            h = res["results"][key]["huqin"]
            line.append(f"huqin fMA3 {h['frame_MA3']*100:.1f} eMA3 {h['event_MA3']*100:.1f} sMA3 {h['segment_MA3']*100:.1f}")
        print("  ".join(line), flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}__{ckpt.name}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
