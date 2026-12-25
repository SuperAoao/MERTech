# GOAT electric guitar (scripts/prepare_goat.py): stored in the EG-Solo layout, so load_data_eg_solo.py reads it
import os

DATASET_ID = "GOAT"
DATASET_ROOT = os.path.join("datasets", "GOAT", "eg")
SPLIT_FILE = os.path.join("data", "splits", "goat", "split_s42.json")
EG_TECHNIQUES = ["normal", "dead", "palm_mute", "slide", "bend", "pull", "hammer", "vibrato", "harmonic"]
NUM_LABELS = len(EG_TECHNIQUES)
MIN_MIDI, MAX_MIDI = 28, 96  # low tunings to the highest fret; notes outside are left out of the pitch target
BATCH_SIZE = 10
