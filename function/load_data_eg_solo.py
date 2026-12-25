"""Load EG_Solo tracks from native audio/ + tech_label/ + note_label/ using a split JSON."""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import torch
import torchaudio.transforms as T
from tqdm import tqdm

from config_eg_solo import (
    DATASET_ROOT,
    FEATURE_RATE,
    HOPS_IN_ONSET,
    MAX_MIDI,
    MERT_SAMPLE_RATE,
    MIN_MIDI,
    NUM_LABELS,
    SAMPLE_RATE,
    SPLIT_FILE,
    TIME_LENGTH,
)


@dataclass(frozen=True)
class EGSoloTrack:
    track_id: str
    audio_path: str
    tech_path: str
    note_path: str


def load_split(split_path: str | Path = SPLIT_FILE) -> Dict:
    path = Path(split_path)
    if not path.is_file():
        raise FileNotFoundError(f"EG_Solo split not found: {path}")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _resample_if_needed(y_np: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return y_np.astype(np.float32)
    resampler = T.Resample(orig_sr, target_sr)
    return resampler(torch.from_numpy(y_np.astype(np.float32))).numpy()


def load_wav_mert_sr(audio_path: str) -> np.ndarray:
    y, _sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    y = _resample_if_needed(y, SAMPLE_RATE, MERT_SAMPLE_RATE)
    return y.astype(np.float32)


def _parse_interval_tsv(path: str, value_key: str) -> List[Tuple[float, float, int]]:
    rows: List[Tuple[float, float, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if value_key not in row:
                raise KeyError(f"{path}: missing column {value_key!r}")
            start = float(row["start"])
            end = float(row["end"])
            value = int(float(row[value_key]))
            if end <= start:
                continue
            rows.append((start, end, value))
    return rows


def build_labels_for_track(
    audio_samples: np.ndarray,
    tech_path: str,
    note_path: str,
    offset: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      tech_label:  (NUM_LABELS, T)
      pitch_label: (n_keys, T)
      onset_label: (1, T)  — rising edges of technique segments
    offset (s) is added to every label time (scripts/align_eg_solo.py); notes starting outside the audio are dropped.
    """
    n_steps = int(FEATURE_RATE * len(audio_samples) / MERT_SAMPLE_RATE)
    n_keys = MAX_MIDI - MIN_MIDI + 1
    tech_label = np.zeros((NUM_LABELS, n_steps), dtype=np.int8)
    pitch_label = np.zeros((n_keys, n_steps), dtype=np.int8)
    onset_label = np.zeros((1, n_steps), dtype=np.int8)

    for start, end, tech_id in _parse_interval_tsv(tech_path, "technique"):
        start, end = start + offset, end + offset
        if start < 0:
            continue
        if tech_id < 0 or tech_id >= NUM_LABELS:
            continue
        left = int(round(start * FEATURE_RATE))
        right = int(round(end * FEATURE_RATE))
        left = max(0, min(n_steps, left))
        right = max(0, min(n_steps, right))
        if right > left:
            tech_label[tech_id, left:right] = 1
            onset_right = min(n_steps, left + HOPS_IN_ONSET)
            onset_label[0, left:onset_right] = 1

    for start, end, midi in _parse_interval_tsv(note_path, "note"):
        start, end = start + offset, end + offset
        if start < 0:
            continue
        if midi < MIN_MIDI or midi > MAX_MIDI:
            continue
        left = int(round(start * FEATURE_RATE))
        right = int(round(end * FEATURE_RATE))
        left = max(0, min(n_steps, left))
        right = max(0, min(n_steps, right))
        if right > left:
            pitch_label[midi - MIN_MIDI, left:right] = 1

    return tech_label, pitch_label, onset_label


def resolve_track(track_id: str, root: str = DATASET_ROOT) -> EGSoloTrack:
    audio_path = os.path.join(root, "audio", f"{track_id}.wav")
    tech_path = os.path.join(root, "tech_label", f"{track_id}.tsv")
    note_path = os.path.join(root, "note_label", f"{track_id}_note.tsv")
    for path in (audio_path, tech_path, note_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing EG_Solo file for {track_id}: {path}")
    return EGSoloTrack(
        track_id=track_id,
        audio_path=audio_path,
        tech_path=tech_path,
        note_path=note_path,
    )


def _chunk_wav(feature: np.ndarray, pad: bool) -> np.ndarray:
    s = int(MERT_SAMPLE_RATE * TIME_LENGTH)
    length = int(np.ceil(len(feature) / s) * s)
    if pad and length > len(feature):
        feature = np.concatenate([feature, np.zeros(length - len(feature), dtype=feature.dtype)])
    chunks = []
    n = int(length / s) if pad else int(np.ceil(len(feature) / s))
    for i in range(n):
        start = i * s
        end = start + s if pad else min(start + s, len(feature))
        chunk = feature[start:end]
        if pad and len(chunk) < s:
            chunk = np.concatenate([chunk, np.zeros(s - len(chunk), dtype=feature.dtype)])
        chunks.append(chunk)
    return np.stack(chunks, axis=0) if pad else chunks


def _chunk_label(mat: np.ndarray, pad: bool) -> np.ndarray:
    """mat: (C, T) -> list/array of (C, s)."""
    s = int(FEATURE_RATE * TIME_LENGTH)
    c, t = mat.shape
    length = int(np.ceil(t / s) * s)
    if pad and length > t:
        mat = np.concatenate([mat, np.zeros((c, length - t), dtype=mat.dtype)], axis=1)
        t = length
    chunks = []
    n = int(t / s) if pad else int(np.ceil(t / s))
    for i in range(n):
        start = i * s
        end = start + s if pad else min(start + s, mat.shape[1])
        chunk = mat[:, start:end]
        if pad and chunk.shape[1] < s:
            chunk = np.concatenate(
                [chunk, np.zeros((c, s - chunk.shape[1]), dtype=mat.dtype)], axis=1
            )
        chunks.append(chunk)
    return np.stack(chunks, axis=0) if pad else chunks


def load_eg_solo_tracks(
    track_ids: Sequence[str],
    root: str = DATASET_ROOT,
    *,
    pad_chunks: bool = True,
    offsets: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and chunk tracks.

    Returns:
      X:   object array or float32 [N, samples] when pad_chunks
      Y:   int8 [N, NUM_LABELS, T]
      Y_p: int8 [N, n_keys, T]
      Y_o: int8 [N, 1, T]
    """
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    yps: List[np.ndarray] = []
    yos: List[np.ndarray] = []

    for track_id in tqdm(list(track_ids), desc="Loading EG_Solo"):
        track = resolve_track(track_id, root=root)
        wav = load_wav_mert_sr(track.audio_path)
        tech, pitch, onset = build_labels_for_track(
            wav, track.tech_path, track.note_path, offsets[track_id]["offset"] if offsets else 0.0)
        x_chunks = _chunk_wav(wav, pad=pad_chunks)
        y_chunks = _chunk_label(tech, pad=pad_chunks)
        yp_chunks = _chunk_label(pitch, pad=pad_chunks)
        yo_chunks = _chunk_label(onset, pad=pad_chunks)
        if pad_chunks:
            xs.append(x_chunks)
            ys.append(y_chunks)
            yps.append(yp_chunks)
            yos.append(yo_chunks)
        else:
            xs.extend(x_chunks)
            ys.extend(y_chunks)
            yps.extend(yp_chunks)
            yos.extend(yo_chunks)

    if pad_chunks:
        X = np.concatenate(xs, axis=0).astype(np.float32)
        Y = np.concatenate(ys, axis=0)
        Y_p = np.concatenate(yps, axis=0)
        Y_o = np.concatenate(yos, axis=0)
    else:
        X = np.empty(len(xs), dtype=object)
        Y = np.empty(len(ys), dtype=object)
        Y_p = np.empty(len(yps), dtype=object)
        Y_o = np.empty(len(yos), dtype=object)
        for i, (x, y, yp, yo) in enumerate(zip(xs, ys, yps, yos)):
            X[i] = x
            Y[i] = y
            Y_p[i] = yp
            Y_o[i] = yo
    return X, Y, Y_p, Y_o


def load_eg_solo_split(
    split: str,
    split_path: str | Path = SPLIT_FILE,
    root: str = DATASET_ROOT,
    *,
    pad_chunks: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    split: 'train' | 'validation' | 'test'
    """
    meta = load_split(split_path)
    root = meta.get("dataset_root", root)  # GOAT: datasets/GOAT/eg
    key = {
        "train": "train_tracks",
        "validation": "validation_tracks",
        "val": "validation_tracks",
        "test": "test_tracks",
    }[split]
    if key not in meta:
        raise KeyError(f"Split file missing {key}: {split_path}")
    track_ids = list(meta[key])
    if not track_ids:
        raise RuntimeError(
            f"Empty EG_Solo split {split!r} in {split_path} "
            f"(validation is unused; train with eval_split=test)"
        )
    offsets = None
    if meta.get("label_offsets"):  # repo-relative JSON; splits without this key use the released label times
        offsets = json.loads((Path(__file__).resolve().parents[1] / meta["label_offsets"]).read_text())
    return load_eg_solo_tracks(track_ids, root=root, pad_chunks=pad_chunks, offsets=offsets)
