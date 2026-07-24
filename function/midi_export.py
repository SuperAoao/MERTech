"""Helpers to decode MERTech pitch/onset predictions into MIDI notes."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
import torch

from lib import extract_notes


def frames_to_notes(
    onset_prob: np.ndarray,
    pitch_prob: np.ndarray,
    *,
    onset_th: float = 0.5,
    frame_th: float = 0.5,
    min_midi: int = 36,
    feature_rate: float = 75.0,
    time_offset_sec: float = 0.0,
) -> List[Tuple[float, float, int, int]]:
    """
    Decode one chunk into notes.

    Returns list of (start_sec, end_sec, midi_pitch, velocity).
    onset_prob: (1, T) or (T,)
    pitch_prob: (P, T)
    """
    onset = np.asarray(onset_prob, dtype=np.float32)
    pitch = np.asarray(pitch_prob, dtype=np.float32)
    if onset.ndim == 1:
        onset = onset.reshape(1, -1)
    if pitch.ndim != 2:
        raise ValueError(f"pitch_prob must be (P, T), got {pitch.shape}")

    t_len = min(onset.shape[-1], pitch.shape[-1])
    onset = onset[:, :t_len]
    pitch = pitch[:, :t_len]

    onsets_t = torch.from_numpy(onset.T.copy())  # (T, 1)
    frames_t = torch.from_numpy(pitch.T.copy())  # (T, P)
    pitches, intervals = extract_notes(
        onsets_t,
        frames_t,
        onset_threshold=onset_th,
        frame_threshold=frame_th,
    )
    if intervals.size == 0:
        return []

    notes: List[Tuple[float, float, int, int]] = []
    for pitch_bin, (onset_f, offset_f) in zip(pitches.tolist(), intervals.tolist()):
        start = float(onset_f) / float(feature_rate) + time_offset_sec
        end = float(offset_f) / float(feature_rate) + time_offset_sec
        if end <= start:
            continue
        midi_pitch = int(min_midi + int(pitch_bin))
        midi_pitch = int(np.clip(midi_pitch, 0, 127))
        # Velocity from peak onset strength near the rising edge.
        f0 = int(onset_f)
        f1 = min(t_len, f0 + 2)
        vel = int(np.clip(float(onset[0, f0:f1].max()) * 100.0, 40, 110))
        notes.append((start, end, midi_pitch, vel))
    return notes


def notes_to_pretty_midi(
    notes: Sequence[Tuple[float, float, int, int]],
    *,
    program: int = 107,  # GM Koto — closest built-in Asian zither; override with guzheng SF2
    instrument_name: str = "Predicted",
) -> pretty_midi.PrettyMIDI:
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=program, name=instrument_name)
    for start, end, pitch, vel in notes:
        inst.notes.append(
            pretty_midi.Note(
                velocity=int(vel),
                pitch=int(pitch),
                start=float(start),
                end=float(end),
            )
        )
    pm.instruments.append(inst)
    return pm


def write_midi(
    notes: Sequence[Tuple[float, float, int, int]],
    path: Path,
    *,
    program: int = 107,
    instrument_name: str = "Predicted",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm = notes_to_pretty_midi(notes, program=program, instrument_name=instrument_name)
    pm.write(str(path))
    return path


def _midi_to_hz(midi_pitch: int) -> float:
    return 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))


def synthesize_wav_simple(
    midi_path: Path,
    wav_path: Path,
    *,
    sample_rate: int = 22050,
) -> Path:
    """Dependency-free sine+decay render (for quick listening without FluidSynth)."""
    import wave

    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    duration = max(pm.get_end_time() + 0.5, 0.5)
    n = int(np.ceil(duration * sample_rate))
    audio = np.zeros(n, dtype=np.float64)
    for inst in pm.instruments:
        for note in inst.notes:
            f0 = _midi_to_hz(int(note.pitch))
            i0 = int(note.start * sample_rate)
            i1 = int(note.end * sample_rate)
            if i1 <= i0:
                i1 = i0 + int(0.05 * sample_rate)
            i1 = min(i1, n)
            i0 = max(0, min(i0, n - 1))
            length = i1 - i0
            if length <= 0:
                continue
            t = np.arange(length, dtype=np.float64) / float(sample_rate)
            # Soft plucked envelope
            env = np.exp(-3.0 * t / max(note.end - note.start, 0.05))
            amp = (float(note.velocity) / 127.0) * 0.25
            partial = amp * env * (
                np.sin(2 * np.pi * f0 * t)
                + 0.35 * np.sin(2 * np.pi * 2 * f0 * t)
                + 0.15 * np.sin(2 * np.pi * 3 * f0 * t)
            )
            audio[i0:i1] += partial
    peak = np.max(np.abs(audio))
    if peak > 1e-8:
        audio = 0.9 * audio / peak
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return wav_path


def synthesize_wav(
    midi_path: Path,
    wav_path: Path,
    *,
    sf2_path: Optional[Path] = None,
    sample_rate: int = 22050,
    program: Optional[int] = None,
) -> Path:
    """Render MIDI to WAV; prefer FluidSynth (+ optional guzheng SF2), else sine.

    Default GM bank uses program 107 (Koto) as the closest Asian zither timbre.
    Pass a dedicated guzheng ``.sf2`` via ``sf2_path`` for true guzheng samples
    (often bank/program 0).
    """
    try:
        import fluidsynth  # noqa: F401

        has_fs = True
    except Exception:
        has_fs = False

    if not has_fs:
        return synthesize_wav_simple(midi_path, wav_path, sample_rate=sample_rate)

    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    if program is not None:
        for inst in pm.instruments:
            if not inst.is_drum:
                inst.program = int(program)
    if sf2_path is None:
        sf2_path = Path(pretty_midi.__file__).resolve().parent / "TimGM6mb.sf2"
    else:
        sf2_path = Path(sf2_path)
        if not sf2_path.exists():
            raise FileNotFoundError(f"SoundFont not found: {sf2_path}")
    audio = pm.fluidsynth(fs=sample_rate, sf2_path=str(sf2_path))
    try:
        import soundfile as sf

        sf.write(str(wav_path), audio, sample_rate)
    except Exception:
        import wave

        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
    return wav_path


def merge_notes(
    note_lists: Iterable[Sequence[Tuple[float, float, int, int]]]
) -> List[Tuple[float, float, int, int]]:
    merged: List[Tuple[float, float, int, int]] = []
    for notes in note_lists:
        merged.extend(notes)
    merged.sort(key=lambda n: (n[0], n[2]))
    return merged
