"""Load CCOM-HuQin Excerpts (audio + per-note PT.csv) as 5 s chunks, same layout as the Tech99 loader.

Per note row in <track>-PT.csv: onset, f0, duration, PT columns.
  technique frames: [round(onset*75), round((onset+duration)*75)) for the note's class
  pitch frames:     same interval, MIDI = round(69 + 12 log2(f0/440)) when f0 > 0
  onset label:      HOPS_IN_ONSET frame(s) at round(onset*75)
Waveform: librosa 44.1 kHz mono -> torchaudio Resample 24 kHz (same path as Tech99).
Decoded tracks are cached as .npz under datasets/CCOM-HuQin/_cache_mert24k/.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import List, Sequence, Tuple

import librosa
import numpy as np
import torch
import torchaudio.transforms as T
from tqdm import tqdm

from config_huqin import (
    DATASET_ROOT, FEATURE_RATE, HOPS_IN_ONSET, MAX_MIDI, MERT_SAMPLE_RATE, MIN_MIDI,
    NUM_LABELS, SAMPLE_RATE, SPLIT_FILE, huqin_class,
)
from load_data_eg_solo import _chunk_label, _chunk_wav

_REPO = Path(__file__).resolve().parents[1]
EXCERPTS_DIR = _REPO / DATASET_ROOT / "Excerpts"
CACHE_DIR = _REPO / "datasets" / "CCOM-HuQin" / "_cache_mert24k"


def list_tracks() -> List[str]:
    """Track ids 'Instrument/Piece-partN/Piece-partN' (relative to Excerpts, no extension)."""
    out = []
    for wav in sorted(EXCERPTS_DIR.glob("*/*/*.wav")):
        if (wav.with_name(wav.stem + "-PT.csv")).exists():
            out.append(str(wav.relative_to(EXCERPTS_DIR).with_suffix("")))
    return out


def read_pt_rows(path) -> List[dict]:
    rows = []
    with open(path, encoding="latin-1") as f:
        for r in csv.DictReader(f):
            try:
                float(r["onset"]); float(r["duration"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(r)
    return rows


def build_labels(n_samples: int, rows: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_steps = int(FEATURE_RATE * n_samples / MERT_SAMPLE_RATE)
    n_keys = MAX_MIDI - MIN_MIDI + 1
    tech = np.zeros((NUM_LABELS, n_steps), dtype=np.int8)
    pitch = np.zeros((n_keys, n_steps), dtype=np.int8)
    onset = np.zeros((1, n_steps), dtype=np.int8)
    for r in rows:
        on = float(r["onset"]); off = on + float(r["duration"])
        a = max(0, min(n_steps, int(round(on * FEATURE_RATE))))
        b = max(0, min(n_steps, int(round(off * FEATURE_RATE))))
        if b <= a:
            b = min(n_steps, a + 1)
        if a >= n_steps:
            continue
        tech[huqin_class(r), a:b] = 1
        onset[0, a:min(n_steps, a + HOPS_IN_ONSET)] = 1
        try:
            f0 = float(r["f0"])
        except (TypeError, ValueError):
            f0 = 0.0
        if f0 > 0:
            m = int(round(69 + 12 * math.log2(f0 / 440.0)))
            if MIN_MIDI <= m <= MAX_MIDI:
                pitch[m - MIN_MIDI, a:b] = 1
    return tech, pitch, onset


def load_track(track_id: str):
    cache = CACHE_DIR / (track_id.replace("/", "__") + ".npz")
    if cache.exists():
        d = np.load(cache)
        return d["wav"], d["tech"], d["pitch"], d["onset"]
    y, _ = librosa.load(str(EXCERPTS_DIR / f"{track_id}.wav"), sr=SAMPLE_RATE, mono=True)
    wav = T.Resample(SAMPLE_RATE, MERT_SAMPLE_RATE)(torch.from_numpy(y.astype(np.float32))).numpy()
    tech, pitch, onset = build_labels(len(wav), read_pt_rows(EXCERPTS_DIR / f"{track_id}-PT.csv"))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, wav=wav, tech=tech, pitch=pitch, onset=onset)
    return wav, tech, pitch, onset


def load_huqin_tracks(track_ids: Sequence[str], *, pad_chunks: bool = True):
    xs, ys, yps, yos = [], [], [], []
    for tid in tqdm(list(track_ids), desc="Loading CCOM-HuQin"):
        wav, tech, pitch, onset = load_track(tid)
        parts = (_chunk_wav(wav, pad=pad_chunks), _chunk_label(tech, pad=pad_chunks),
                 _chunk_label(pitch, pad=pad_chunks), _chunk_label(onset, pad=pad_chunks))
        for lst, p in zip((xs, ys, yps, yos), parts):
            (lst.append if pad_chunks else lst.extend)(p)
    if pad_chunks:
        return (np.concatenate(xs).astype(np.float32), np.concatenate(ys),
                np.concatenate(yps), np.concatenate(yos))
    outs = []
    for lst in (xs, ys, yps, yos):
        arr = np.empty(len(lst), dtype=object)
        for i, v in enumerate(lst):
            arr[i] = v
        outs.append(arr)
    return tuple(outs)


def load_huqin_split(split: str, split_path=SPLIT_FILE, *, pad_chunks: bool = True):
    path = Path(split_path)
    if not path.is_absolute():
        path = _REPO / path
    meta = json.loads(path.read_text(encoding="utf-8"))
    key = {"train": "train_tracks", "validation": "validation_tracks", "val": "validation_tracks",
           "test": "test_tracks"}[split]
    return load_huqin_tracks(meta[key], pad_chunks=pad_chunks)
