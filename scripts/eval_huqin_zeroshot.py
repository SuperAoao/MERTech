#!/usr/bin/env python
"""Zero-shot cross-instrument evaluation on CCOM-HuQin (bowed huqin family).

Guzheng-trained checkpoints are run, unchanged, on the 57 annotated HuQin
excerpts. Only the techniques shared with the Guzheng label space are scored:

    HuQin Vibrato       -> vibrato (0)
    HuQin Port / UPort  -> UP (2)
    HuQin Port / DPort  -> DP (3)
    HuQin Tremolo       -> tremolo (5)   (91 notes, 62 from one performer: reported, not averaged)

Labels are built like Guzheng_Tech99 (function/load_data.py): every row of
<excerpt>-PT.csv is a segment [onset, onset+duration); its mapped class is on
over the segment, and the onset target is one frame at each row onset (all
rows, including rows without a technique). Audio goes through the same
librosa(44.1 kHz) -> Resample(24 kHz) path and is cut into 5 s chunks.

Reported per class and as macro over {vibrato, UP, DP} (MA3):
  frame F1                 frame-level, threshold EVAL_FRAME_THRESHOLD
  event F1                 project decode with the model's own onsets (50 ms)
  event F1 (GT onsets)     same decode with ground-truth segment onsets: isolates
                           technique recognition from onset detection
  segment F1               GT segments; a class is predicted for a segment if its
                           mean frame probability over the segment exceeds the threshold

  python scripts/eval_huqin_zeroshot.py --run runs/guzheng/<protocol>/<run> [--run ...]

Writes experiments/analysis/huqin_zeroshot/<run>__<ckpt>.json and caches data
and predictions under experiments/analysis/huqin_zeroshot/cache/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
import torchaudio.transforms as T
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    apply_experiment_config,
    find_best_checkpoint,
    load_sslnet_state_dict,
    resolve_config_for_run,
)
from metrics_ipt import IPT_NAMES, _event_f1_for_class_concat  # noqa: E402
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402

HUQIN_ROOT = ROOT / "datasets" / "CCOM-HuQin" / "CCOM-HuQin-v2.0.1-audios"
OUT_DIR = ROOT / "experiments" / "analysis" / "huqin_zeroshot"
FEATURE_RATE = 75
MERT_SR = 24000
LOAD_SR = 44100  # same decode path as load_data.get_wav
CHUNK_S = 5
CLASS_MAP = {"Vibrato": 0, "UPort": 2, "DPort": 3, "Tremolo": 5}
MAIN = [0, 2, 3]
REPORT = [0, 2, 3, 5]
FAMILY = {"Erhu-1": "erhu", "Erhu-2": "erhu", "Erhu-3": "erhu", "Gaohu": "erhu", "Zhonghu": "erhu",
          "SopranoBanhu": "banhu", "AltoBanhu": "banhu", "TenorBanhu": "banhu", "BassBanhu": "banhu",
          "Zhuihu": "zhuihu"}


def row_class(r):
    if r["PT1-1"] == "Vibrato":
        return 0
    if r["PT1-1"] == "Port":
        return {"UPort": 2, "DPort": 3}.get(r["PT1-2"])
    if r["PT1-1"] == "Tremolo":
        return 5
    return None


def build_excerpt(wav: Path):
    y, _ = librosa.load(str(wav), sr=LOAD_SR)
    x = T.Resample(LOAD_SR, MERT_SR)(torch.from_numpy(y)).numpy().astype(np.float32)
    n = int(FEATURE_RATE * len(x) // MERT_SR)
    ipt = np.zeros((7, n), np.float32)
    onset = np.zeros((1, n), np.float32)
    segs = []
    pt_csv = wav.with_name(wav.stem + "-PT.csv")
    with open(pt_csv, encoding="latin-1") as f:
        for r in csv.DictReader(f):
            on, dur = float(r["onset"]), float(r["duration"])
            a = int(round(on * FEATURE_RATE))
            b = min(n, int(round((on + dur) * FEATURE_RATE)))
            if a >= n:
                continue
            onset[0, a] = 1
            c = row_class(r)
            if c is not None:
                ipt[c, a:b] = 1
            if b > a:
                segs.append((a, b, -1 if c is None else c))
    return x, ipt, onset, segs


def load_huqin(cache: Path):
    if cache.exists():
        return torch.load(cache)
    items = []
    for wav in sorted(HUQIN_ROOT.glob("Excerpts/*/*/*.wav")):
        x, ipt, onset, segs = build_excerpt(wav)
        items.append(dict(name=wav.stem, instrument=wav.parts[-3], x=x, ipt=ipt, onset=onset, segs=segs))
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(items, cache)
    return items


def chunks(items):
    """Same as load(pad_chunks=False): padded audio chunks, unpadded label chunks."""
    s_wav, s_lab = MERT_SR * CHUNK_S, FEATURE_RATE * CHUNK_S
    out = []
    for it in items:
        x = it["x"]
        n_ch = int(np.ceil(len(x) / s_wav))
        x = np.concatenate([x, np.zeros(n_ch * s_wav - len(x), np.float32)])
        for i in range(n_ch):
            lab = slice(i * s_lab, min((i + 1) * s_lab, it["ipt"].shape[1]))
            if lab.start >= it["ipt"].shape[1]:
                continue
            out.append(dict(item=it["name"], instrument=it["instrument"], k=i,
                            x=x[i * s_wav:(i + 1) * s_wav], ipt=it["ipt"][:, lab], onset=it["onset"][:, lab]))
    return out


def predict(run_dir: Path, ckpt: Path, chs, cache: Path):
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return list(d["ipt"]), list(d["onset"])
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
    proc = Wav2Vec2FeatureExtractor.from_pretrained(config_mod.URL, trust_remote_code=True)
    p_ipt, p_on = [], []
    with torch.no_grad():
        for c in chs:
            data = proc(c["x"], sampling_rate=MERT_SR, return_tensors="pt")["input_values"].float().to(config_mod.device)
            ipt, _, onset = model(data)
            t = c["ipt"].shape[1]
            p_ipt.append(torch.sigmoid(ipt.squeeze(0)).cpu().numpy()[:, :t])
            p_on.append(torch.sigmoid(onset.squeeze(0)).cpu().numpy()[:, :t])
    cache.parent.mkdir(parents=True, exist_ok=True)

    def obj(L):
        a = np.empty(len(L), dtype=object)
        for i, v in enumerate(L):
            a[i] = v
        return a

    np.savez(cache, ipt=obj(p_ipt), onset=obj(p_on))
    return p_ipt, p_on


def f1(tp, fp, fn):
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def frame_f1(p_ipt, chs, idx, th):
    out = {}
    for c in REPORT:
        tp = fp = fn = 0
        for i in idx:
            pr = p_ipt[i][c] > th
            gt = chs[i]["ipt"][c] > 0.5
            tp += int((pr & gt).sum()); fp += int((pr & ~gt).sum()); fn += int((~pr & gt).sum())
        out[IPT_NAMES[c]] = f1(tp, fp, fn)
    return out


def event_f1(p_ipt, p_on, chs, idx, on_th, fr_th, gt_onsets=False):
    tar = [chs[i]["ipt"] for i in idx]
    ton = [chs[i]["onset"] for i in idx]
    pon = ton if gt_onsets else [p_on[i].reshape(1, -1) for i in idx]
    pip = [p_ipt[i] for i in idx]
    return {IPT_NAMES[c]: _event_f1_for_class_concat(pip, tar, pon, ton, c, on_th, fr_th) for c in REPORT}


def segment_f1(p_ipt, chs, items, th):
    """GT segments over whole excerpts: mean prob per segment -> labels."""
    by_item = {}
    for i, c in enumerate(chs):
        by_item.setdefault(c["item"], []).append((c["k"], p_ipt[i]))
    stats = {c: [0, 0, 0] for c in REPORT}
    for it in items:
        parts = sorted(by_item[it["name"]], key=lambda z: z[0])
        P = np.concatenate([p for _, p in parts], axis=1)
        for a, b, cls in it["segs"]:
            b = min(b, P.shape[1])
            if b <= a:
                continue
            m = P[:, a:b].mean(1)
            for c in REPORT:
                pr, gt = m[c] > th, cls == c
                stats[c][0] += pr and gt; stats[c][1] += pr and not gt; stats[c][2] += gt and not pr
    return {IPT_NAMES[c]: f1(*stats[c]) for c in REPORT}


def ma3(d):
    return float(np.mean([d[IPT_NAMES[c]] for c in MAIN]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    args = ap.parse_args()

    items = load_huqin(OUT_DIR / "cache" / "huqin_data.pt")
    chs = chunks(items)
    counts = {IPT_NAMES[c]: int(sum(1 for it in items for s in it["segs"] if s[2] == c)) for c in REPORT}
    print(f"HuQin: {len(items)} excerpts, {len(chs)} chunks, segments per class {counts}")

    for run in args.run:
        run_dir = Path(run).resolve()
        ckpt = Path(find_best_checkpoint(str(run_dir)))
        name = run_dir.relative_to(ROOT / "runs").as_posix().replace("/", "__")
        p_ipt, p_on = predict(run_dir, ckpt, chs, OUT_DIR / "cache" / f"pred__{name}__{ckpt.name}.npz")
        cfg = resolve_config_for_run(run_dir)
        apply_experiment_config(cfg, run_dir=str(run_dir))
        on_th, fr_th = float(config_mod.EVAL_ONSET_THRESHOLD), float(config_mod.EVAL_FRAME_THRESHOLD)

        groups = {"all": list(range(len(chs)))}
        for fam in sorted(set(FAMILY.values())):
            groups[fam] = [i for i, c in enumerate(chs) if FAMILY.get(c["instrument"]) == fam]
        res = {"run": str(run_dir), "checkpoint": ckpt.name, "segment_counts": counts, "groups": {}}
        for g, idx in groups.items():
            r = {
                "n_chunks": len(idx),
                "frame": frame_f1(p_ipt, chs, idx, fr_th),
                "event": event_f1(p_ipt, p_on, chs, idx, on_th, fr_th),
                "event_gt_onsets": event_f1(p_ipt, p_on, chs, idx, on_th, fr_th, gt_onsets=True),
            }
            for k in ("frame", "event", "event_gt_onsets"):
                r[k]["MA3"] = ma3(r[k])
            res["groups"][g] = r
        seg = segment_f1(p_ipt, chs, items, fr_th)
        seg["MA3"] = ma3(seg)
        res["groups"]["all"]["segment"] = seg

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / f"{name}__{ckpt.name}.json"
        out.write_text(json.dumps(res, indent=2))
        a = res["groups"]["all"]
        print(f"== {name} {ckpt.name}")
        for k in ("frame", "event", "event_gt_onsets", "segment"):
            print(f"  {k:16s} " + "  ".join(f"{n} {v*100:5.1f}" for n, v in a[k].items()))
        for g in groups:
            if g != "all":
                print(f"  [{g:6s}] frame MA3 {res['groups'][g]['frame']['MA3']*100:5.1f}  "
                      f"event MA3 {res['groups'][g]['event']['MA3']*100:5.1f}")
        print(f"  -> {out}")


if __name__ == "__main__":
    main()
