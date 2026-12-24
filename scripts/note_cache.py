#!/usr/bin/env python
"""Cache a trained run's per-chunk outputs for post-hoc note-level experiments.

For each chunk of a split (unpadded chunking, same as test.py) it stores
  feat    [T, D] float16  task features fed to the IPT/pitch heads (x_task)
  ipt     [C, T] float16  final IPT probabilities (after any NoteHead fusion)
  ipt_fr  [C, T] float16  IPT probabilities before NoteHead fusion (= ipt without a NoteHead)
  pitch   [P, T] float16  pitch probabilities
  onset   [T]    float16  onset probability
  y [C, T] uint8, y_on [T] uint8   IPT / onset labels
and, for NoteHead runs, the head's note logits on the predicted segments
  note_logits [S, C] float32, note_segs [S, 2] int32 (start, end) per chunk.

    python scripts/note_cache.py --run runs/huqin/huqin_lrfix/mertech_baseline_s42 \
        --splits train validation test
Output: <run>/note_cache/<checkpoint>/<split>.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    _is_eg_solo_dataset,
    _is_huqin_dataset,
    apply_experiment_config,
    find_best_checkpoint,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from load_data import load  # noqa: E402
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402


def load_split(split):
    if _is_huqin_dataset(config_mod.DATASET):
        from load_data_huqin import load_huqin_split
        X, Y, _, Y_o = load_huqin_split(split, config_mod.SPLIT_FILE, pad_chunks=False)
    elif _is_eg_solo_dataset(config_mod.DATASET):
        from load_data_eg_solo import load_eg_solo_split
        X, Y, _, Y_o = load_eg_solo_split(split, config_mod.SPLIT_FILE, pad_chunks=False)
    else:
        root = Path(config_mod.dataset_dir())
        X, Y, _, Y_o, _, _ = load(str(root / "data"), str(root / "labels"), [split], None, None, pad_chunks=False)
    return X, Y, Y_o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default=None, help="file inside the run (default: best_e_*)")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    args = ap.parse_args()

    rd = Path(args.run).resolve()
    ck = (rd / args.checkpoint) if args.checkpoint else Path(find_best_checkpoint(str(rd)))
    cfg = resolve_config_for_run(rd)
    apply_experiment_config(cfg, run_dir=str(rd))
    model = SSLNet(url=config_mod.URL,
                   class_num=config_mod.NUM_LABELS * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
                   weight_sum=1, freeze_all=config_mod.FREEZE_ALL).to(config_mod.device)
    load_sslnet_state_dict(model, ck)
    model.eval()

    # Capture x_task (input of backend) and the pre-fusion IPT logits.
    cap = {}
    model.backend.register_forward_hook(lambda m, inp, out: cap.__setitem__("feat", inp[0].detach()))
    if model.note_head is not None:
        orig_fuse = model.note_head.fuse

        def fuse(frame_logits, frame_note):
            cap["ipt_fr"] = frame_logits.detach()
            return orig_fuse(frame_logits, frame_note)
        model.note_head.fuse = fuse

    proc = Wav2Vec2FeatureExtractor.from_pretrained(config_mod.URL, trust_remote_code=True)
    out_dir = rd / "note_cache" / ck.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        t0 = time.time()
        X, Y, Y_o = load_split(split)
        recs = []
        with torch.no_grad():
            for i, x in enumerate(X):
                data = proc(x, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt")["input_values"]
                data = data.float().to(config_mod.device)
                cap.clear()
                ipt, pitch, onset = model(data)
                t_len = Y[i].shape[-1]
                rec = dict(
                    feat=cap["feat"][0, :t_len].half().cpu().numpy(),
                    ipt=torch.sigmoid(ipt[0, :, :t_len]).half().cpu().numpy(),
                    pitch=torch.sigmoid(pitch[0, :, :t_len]).half().cpu().numpy(),
                    onset=torch.sigmoid(onset[0, 0, :t_len]).half().cpu().numpy(),
                    y=(np.asarray(Y[i][:, :t_len]) >= 0.5).astype(np.uint8),
                    y_on=(np.asarray(Y_o[i]).reshape(-1)[:t_len] >= 0.5).astype(np.uint8),
                )
                rec["ipt_fr"] = (torch.sigmoid(cap["ipt_fr"][0, :, :t_len]).half().cpu().numpy()
                                 if "ipt_fr" in cap else rec["ipt"])
                if model.note_head is not None and model._note_logits is not None:
                    segs = model._note_segments.cpu().numpy()
                    rec["note_logits"] = model._note_logits.float().cpu().numpy()
                    rec["note_segs"] = segs[:, 1:3].astype(np.int32)
                recs.append(rec)
        meta = dict(run=str(rd), checkpoint=ck.name, split=split, classes=None,
                    num_labels=config_mod.NUM_LABELS, min_midi=config_mod.MIN_MIDI, max_midi=config_mod.MAX_MIDI)
        try:
            import metrics_ipt
            meta["classes"] = list(metrics_ipt.IPT_NAMES)
        except Exception:
            pass
        with open(out_dir / f"{split}.pkl", "wb") as f:
            pickle.dump(dict(meta=meta, chunks=recs), f, protocol=4)
        print(f"[{split}] {len(recs)} chunks -> {out_dir / (split + '.pkl')}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
