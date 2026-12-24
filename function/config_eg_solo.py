# EG_Solo dataset constants (electric guitar solos with backing track)
from __future__ import annotations

import os

import torch

DATASET_ID = "EG_Solo"
DATASET_ROOT = os.path.join("datasets", "EG_Solo")
SPLIT_FILE = os.path.join("data", "splits", "eg_solo", "eg_solo_train_test_13.json")

# Technique ids match tech_label/*.tsv integer codes 0..8
EG_TECHNIQUES = ["normal", "slide", "bend", "trill", "mute", "pull", "harmonic", "hammer", "tap"]
NUM_LABELS = len(EG_TECHNIQUES)
EG_TECH_TO_IDX = {name: i for i, name in enumerate(EG_TECHNIQUES)}

# Pitch range observed in note_label (MIDI 52..98)
MIN_MIDI = 52
MAX_MIDI = 98

URL = "m-a-p/MERT-v1-95M"
SAMPLE_RATE = 44100
MERT_SAMPLE_RATE = 24000 if "MERT" in URL else 16000
FEATURE_RATE = 75
TIME_LENGTH = 5
LENGTH = FEATURE_RATE * TIME_LENGTH
HOPS_IN_ONSET = 1

BATCH_SIZE = 10
device = "cuda:0" if torch.cuda.is_available() else "cpu"
