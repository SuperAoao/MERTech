# CCOM-HuQin dataset constants (in-domain training on the Excerpts subset).
from __future__ import annotations

import os

import torch

DATASET_ID = "CCOM-HuQin"
DATASET_ROOT = os.path.join("datasets", "CCOM-HuQin", "CCOM-HuQin-v2.0.1-audios")
SPLIT_FILE = os.path.join("data", "splits", "huqin", "huqin_piece_split_s42.json")

# 10 classes: PT1-1 level, Port split by direction (PT1-2), every note has one class.
#   Trill = DaYin + Trill; DTG = DunG + TiaoG; Port without direction (5 notes) -> UPort.
HUQIN_CLASSES = ["Normal", "Vibrato", "UPort", "DPort", "Trill", "DTG", "Tremolo", "Pizz", "DianG", "PaoG"]
NUM_LABELS = len(HUQIN_CLASSES)

# Note f0 range in the Excerpts PT annotations: MIDI 50..103
MIN_MIDI = 50
MAX_MIDI = 103

URL = "m-a-p/MERT-v1-95M"
SAMPLE_RATE = 44100            # same path as the Tech99 loader: librosa 44.1 kHz -> Resample 24 kHz
MERT_SAMPLE_RATE = 24000 if "MERT" in URL else 16000
FEATURE_RATE = 75
TIME_LENGTH = 5
LENGTH = FEATURE_RATE * TIME_LENGTH
HOPS_IN_ONSET = 1              # same as Tech99 config

BATCH_SIZE = 10
device = "cuda:0" if torch.cuda.is_available() else "cpu"


def huqin_class(row: dict) -> int:
    """Map one PT.csv row to a class index."""
    pt1 = (row.get("PT1-1") or "").strip()
    pt2 = (row.get("PT1-2") or "").strip()
    if not pt1:
        return 0
    if pt1 == "Port":
        return 3 if pt2 == "DPort" else 2
    return {"Vibrato": 1, "Trill": 4, "DTG": 5, "Tremolo": 6, "Pizz": 7, "DianG": 8, "PaoG": 9}[pt1]
