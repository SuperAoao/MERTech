#config
from __future__ import annotations

import os
from typing import Optional

import torch

# --- Experiment metadata (set by scripts/train.py via experiment_config) ---
EXPERIMENT_ID = "default"
RUN_DIR = None
SEED = 42

URL = "m-a-p/MERT-v1-95M" #model URL
TIME_LENGTH = 5 #5 seconds
LENGTH = 375 #number of frame in 3 seconds,225
NUM_LABELS = 7 #number of IPTs
BATCH_SIZE = 10
SAMPLE_RATE = 44100 #Raw audio sampling rate
MERT_SAMPLE_RATE = 24000 if "MERT" in URL else 16000 #input audio sampling rate of MERT
# ao: 75 frames per second
FEATURE_RATE = 75 # FEATURE_RATE = 1000//ZHEN_LENGTH，Sampling rate of feature extracted from MERT
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
TWO_STEP = False # Whether two-step finetuning
LIN_EPOCH = 5 #If fine-tuning is done in two steps, which epochs should we start fine-tuning the pre-trained model
FREEZE_ALL = False # Whether to freeze all parameters of the self-supervised pre-training model
EARLY_STOPPING = 1000  # patience in epochs (only used when ENABLE_EARLY_STOPPING is True)

# --- Optional Feature Pyramid Transformer (Option A) ---
# Inserts a multi-scale temporal context module between MERT frontend and task heads.
USE_FPT = True
# number of pyramid levels (including the finest/original resolution)
FPT_LEVELS = 3
# transformer encoder layers per level
FPT_NUM_LAYERS = 1
# attention heads (must divide MERT hidden dim: 768/1024)
FPT_NUM_HEADS = 8
FPT_DROPOUT = 0.1
# Pyramid style: fpn  = parallel strided-conv pyramid, linear upsample + add
#                        (TemporalPyramidTransformer, all runs before 2026-12-08)
#                unet = sequential encoder, learned upsample, concat skip + conv refine
#                        (TemporalUNetTransformer)
FPT_STYLE = "fpn"
# Residual gate after pyramid fusion: x + scale * fused.
#   learnable: scale = tanh(res_gate), res_gate init 0 (identity at start)
#   fixed:     scale = FPT_RES_GATE_VALUE (no Parameter; value 1.0 => x + fused)
FPT_RES_GATE_MODE = "learnable"  # learnable | fixed
FPT_RES_GATE_VALUE = 1.0
# Route onset head from raw MERT features while IPT/pitch use FPT output (requires USE_FPT).
USE_FPT_ONSET_BYPASS = False
# Route PN head from raw MERT features while IPT/pitch/onset (if not bypassed) use FPT (requires USE_FPT).
USE_PN_HEAD_BYPASS = False

# --- Optional PN discriminator head (dedicated PN vs vibrato/plucks) ---
USE_PN_HEAD = False
PN_HEAD_CONTEXT = 5  # temporal conv radius (frames each side)
PN_HEAD_HIDDEN = 256
PN_HEAD_DROPOUT = 0.2
PN_HEAD_USE_PLUCK_GATE = True
PN_HEAD_USE_ONSET_GATE = False
PN_FUSION_ALPHA = 0.7  # blend: alpha * PN_head + (1-alpha) * IPT channel 6
# --- Optional note-level IPT head (NoteHead) ---
# Pools frame features inside onset-delimited notes, predicts one IPT vector per
# note and adds tanh(gate) * note_logit to the frame logits (gate init 0).
USE_NOTE_HEAD = False
NOTE_HEAD_HIDDEN = 256
NOTE_HEAD_DROPOUT = 0.1
NOTE_HEAD_BROADCAST = "segment"  # segment: whole note | onset: first 4 frames
NOTE_HEAD_TRAIN_SEGMENTS = "gt"  # gt: ground-truth onsets in training | pred
NOTE_HEAD_LOSS_WEIGHT = 1.0  # note-level BCE weight (model-specific aux loss)
NOTE_HEAD_PITCH = False  # add pitch-trajectory features (from the pitch head) to each note
NOTE_HEAD_CTX = False  # BiGRU over the notes of a chunk (neighbouring-note context)
NOTE_HEAD_DECISION = "add"  # add: gated add only | onset_replace: at eval, the note probability
                            # replaces the fused output on the note's first 4 frames (event label)
PN_IDX = 6  # dianyin / PN row in IPT_label
PLUCKS_IDX = 1  # boxian / plucks row

# Checkpoint / early stopping (overridden per experiment in configs/*.yaml)
ENABLE_EARLY_STOPPING = True
BEST_CHECKPOINT_METRIC = "combined"
# Keep one optimizer/scheduler across the full run instead of recreating them
# every epoch. Enable per experiment to compare against legacy behavior.
USE_FIXED_OPTIMIZER_SCHEDULER = False
SCHEDULER_ETA_MIN_RATIO = 0.01

# Training loss: loss + PITCH_LOSS_WEIGHT * loss_p + ONSET_LOSS_WEIGHT * loss_o
PITCH_LOSS_WEIGHT = 0.5
ONSET_LOSS_WEIGHT = 1.0
PN_HEAD_LOSS_WEIGHT = 2.0
PN_HEAD_POS_WEIGHT = 5.0  # BCE weight on positive PN frames

saveName = "mul_onset7_pitch_IPT_share_weight_weighted_loss-" + URL.split("/")[-1] #name of the model to save and load
# Dataset id under DATASETS_ROOT (e.g. datasets/Guzheng_Tech99). May also be an
# absolute path or an already-rooted relative path.
DATASETS_ROOT = "datasets"
DATASET = "Guzheng_Tech99"
SPLIT_FILE = None  # optional path; used by EG_Solo (and similar) native loaders


def dataset_dir(
    dataset: Optional[str] = None, datasets_root: Optional[str] = None
) -> str:
    """Resolve on-disk dataset directory from id or path."""
    name = DATASET if dataset is None else dataset
    root = DATASETS_ROOT if datasets_root is None else datasets_root
    if not name:
        raise ValueError("dataset name is empty")
    if os.path.isabs(name):
        return name
    norm = name.replace("\\", "/")
    root_norm = root.replace("\\", "/").rstrip("/")
    if norm == root_norm or norm.startswith(root_norm + "/"):
        return name
    return os.path.join(root, name)

MIN_MIDI = 36 #音域内最低音的midi值 C2 36
MAX_MIDI = 87 #音域内最高音的midi值 Eb6 87
HOPS_IN_ONSET = 1 #onset跨越几帧

# Per-epoch IPT validation callback (frame / event MI-F1 & MA-F1)
EVAL_ONSET_THRESHOLD = 0.5
EVAL_FRAME_THRESHOLD = 0.5
EVAL_ONSET_TOLERANCE = 0.05
EVAL_EVENT_GAP_SECONDS = 1.0

# Tremolo (yaozhi) event extraction: suppress repeated onset peaks at the same pitch
# while tremolo frames remain active (eval / test only; does not affect training).
TREMOLO_IDX = 5
EVAL_TREMOLO_ONSET_SUPPRESS = False
EVAL_TREMOLO_ONSET_SUPPRESS_PITCH_THRESHOLD = 0.5
# Move onset peaks that fall just before a tremolo region into the region start
# (frames). 0 disables. Used only when EVAL_TREMOLO_ONSET_SUPPRESS is on.
EVAL_TREMOLO_ONSET_SUPPRESS_ALIGN_LOOKBACK = 0

# Per-class threshold sweep on validation (onset_th x frame_th grid)
THRESHOLD_SWEEP_VALUES = [0.3, 0.4, 0.5, 0.6]
THRESHOLD_SWEEP_EVERY_EPOCH = True
# None = sweep all 7 IPT classes; or e.g. [5, 6] for scarce classes only
THRESHOLD_SWEEP_FOCUS_CLASSES = None

# Failure-mode plots: high frame F1 but low event F1
FAILURE_INSPECTION = True
FAILURE_FRAME_F1_MIN = 0.8
FAILURE_EVENT_F1_MAX = 0.4
FAILURE_MAX_PLOTS_PER_CLASS = 3
FAILURE_FOCUS_CLASSES = [5, 6]

# Live training curves via Visdom (requires: python -m visdom.server on port 8097)
USE_VISDOM = False
