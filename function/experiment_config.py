"""
Experiment configuration: load YAML, apply to function.config, manage run directories.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

import torch

import config as config_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_ROOT = REPO_ROOT / "runs" / "guzheng"


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def default_experiment_dict() -> Dict[str, Any]:
    """Build a nested experiment dict from current function.config defaults."""
    return {
        "experiment_id": "default",
        "seed": 42,
        "datasets_root": config_mod.DATASETS_ROOT,
        "dataset": config_mod.DATASET,
        "model": {
            "url": config_mod.URL,
            "freeze_all": config_mod.FREEZE_ALL,
            "use_fpt": config_mod.USE_FPT,
            "fpt_levels": config_mod.FPT_LEVELS,
            "fpt_num_layers": config_mod.FPT_NUM_LAYERS,
            "fpt_num_heads": config_mod.FPT_NUM_HEADS,
            "fpt_dropout": config_mod.FPT_DROPOUT,
            "fpt_style": config_mod.FPT_STYLE,
            "fpt_res_gate_mode": config_mod.FPT_RES_GATE_MODE,
            "fpt_res_gate_value": config_mod.FPT_RES_GATE_VALUE,
            "use_fpt_onset_bypass": config_mod.USE_FPT_ONSET_BYPASS,
            "use_pn_head_bypass": config_mod.USE_PN_HEAD_BYPASS,
            "use_pn_head": config_mod.USE_PN_HEAD,
            "pn_head_context": config_mod.PN_HEAD_CONTEXT,
            "pn_head_hidden": config_mod.PN_HEAD_HIDDEN,
            "pn_head_dropout": config_mod.PN_HEAD_DROPOUT,
            "pn_head_use_pluck_gate": config_mod.PN_HEAD_USE_PLUCK_GATE,
            "pn_head_use_onset_gate": config_mod.PN_HEAD_USE_ONSET_GATE,
            "pn_fusion_alpha": config_mod.PN_FUSION_ALPHA,
            "use_note_head": config_mod.USE_NOTE_HEAD,
            "note_head_hidden": config_mod.NOTE_HEAD_HIDDEN,
            "note_head_dropout": config_mod.NOTE_HEAD_DROPOUT,
            "note_head_broadcast": config_mod.NOTE_HEAD_BROADCAST,
            "note_head_train_segments": config_mod.NOTE_HEAD_TRAIN_SEGMENTS,
            "note_head_loss_weight": config_mod.NOTE_HEAD_LOSS_WEIGHT,
            "note_head_pitch": config_mod.NOTE_HEAD_PITCH,
            "note_head_ctx": config_mod.NOTE_HEAD_CTX,
            "note_head_decision": config_mod.NOTE_HEAD_DECISION,
        },
        "training": {
            "lr": 1e-3,
            "max_epochs": 10000,
            "batch_size": config_mod.BATCH_SIZE,
            "validation_interval": 5,
            "save_interval": 100,
            "early_stopping": config_mod.EARLY_STOPPING,
            "enable_early_stopping": config_mod.ENABLE_EARLY_STOPPING,
            "best_checkpoint_metric": config_mod.BEST_CHECKPOINT_METRIC,
            "use_fixed_optimizer_scheduler": config_mod.USE_FIXED_OPTIMIZER_SCHEDULER,
            "scheduler_eta_min_ratio": config_mod.SCHEDULER_ETA_MIN_RATIO,
        },
        "loss": {
            "pitch_weight": config_mod.PITCH_LOSS_WEIGHT,
            "onset_weight": config_mod.ONSET_LOSS_WEIGHT,
            "pn_head_weight": config_mod.PN_HEAD_LOSS_WEIGHT,
            "pn_head_pos_weight": config_mod.PN_HEAD_POS_WEIGHT,
        },
        "eval": {
            "onset_threshold": config_mod.EVAL_ONSET_THRESHOLD,
            "frame_threshold": config_mod.EVAL_FRAME_THRESHOLD,
            "onset_tolerance": config_mod.EVAL_ONSET_TOLERANCE,
            "event_gap_seconds": config_mod.EVAL_EVENT_GAP_SECONDS,
            "threshold_sweep_values": list(config_mod.THRESHOLD_SWEEP_VALUES),
            "threshold_sweep_every_epoch": config_mod.THRESHOLD_SWEEP_EVERY_EPOCH,
            "threshold_sweep_focus_classes": config_mod.THRESHOLD_SWEEP_FOCUS_CLASSES,
            "failure_inspection": config_mod.FAILURE_INSPECTION,
            "failure_frame_f1_min": config_mod.FAILURE_FRAME_F1_MIN,
            "failure_event_f1_max": config_mod.FAILURE_EVENT_F1_MAX,
            "failure_max_plots_per_class": config_mod.FAILURE_MAX_PLOTS_PER_CLASS,
            "failure_focus_classes": list(config_mod.FAILURE_FOCUS_CLASSES),
            "tremolo_onset_suppress": {
                "enabled": config_mod.EVAL_TREMOLO_ONSET_SUPPRESS,
                "pitch_threshold": config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_PITCH_THRESHOLD,
                "align_lookback_frames": config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_ALIGN_LOOKBACK,
            },
        },
        "runtime": {
            "cuda_device": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "use_visdom": config_mod.USE_VISDOM,
        },
    }


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_experiment_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    return _deep_merge(default_experiment_dict(), user_cfg)


# ---------------------------------------------------------------------------
# Protocol + model composition (strict: no silent fallback to config.py)
# ---------------------------------------------------------------------------
# A *protocol* fixes everything about how a model is trained and evaluated
# (data split, optimizer/schedule, loss weights, decoding, checkpoint metric).
# A *model* fixes only the architecture. A run = protocol + model + seed.

PROTOCOLS_DIR = REPO_ROOT / "configs" / "protocols"
MODELS_DIR = REPO_ROOT / "configs" / "models"

# Top-level protocol keys that must be present besides training/loss/eval.
_PROTOCOL_REQUIRED_TOP = ("protocol_id", "dataset", "train_groups", "eval_split")
_PROTOCOL_OPTIONAL_TOP = ("description", "datasets_root", "split_file", "runtime")
_PROTOCOL_SECTIONS = ("training", "loss", "eval")


def _flatten_keys(d: Dict[str, Any], prefix: str = "") -> List[str]:
    keys: List[str] = []
    for k, v in d.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            keys.extend(_flatten_keys(v, path + "."))
        else:
            keys.append(path)
    return keys


def _required_section_keys(sections: tuple) -> List[str]:
    defaults = default_experiment_dict()
    keys: List[str] = []
    for s in sections:
        keys.extend(_flatten_keys(defaults[s], s + "."))
    return keys


def defaulted_keys(user_cfg: Dict[str, Any]) -> List[str]:
    """Keys a legacy --config YAML did not set, i.e. silently taken from config.py."""
    required = _required_section_keys(("model",) + _PROTOCOL_SECTIONS)
    given = set(_flatten_keys(user_cfg))
    return [k for k in required if k not in given]


def _read_yaml(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at top level")
    return data


def resolve_named_yaml(name_or_path: str, base_dir: Path) -> Path:
    """Accept 'paper_repro' or a path; return the YAML file path."""
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml"):
        return p.resolve()
    return (base_dir / f"{name_or_path}.yaml").resolve()


def validate_protocol(proto: Dict[str, Any], path: Path) -> None:
    errors: List[str] = []
    for k in _PROTOCOL_REQUIRED_TOP:
        if k not in proto:
            errors.append(f"missing top-level key: {k}")
    if "model" in proto:
        errors.append("protocol must not contain a 'model' section (put it in configs/models/)")
    allowed_top = set(_PROTOCOL_REQUIRED_TOP) | set(_PROTOCOL_OPTIONAL_TOP) | set(_PROTOCOL_SECTIONS)
    for k in proto:
        if k not in allowed_top and k != "model":
            errors.append(f"unknown top-level key: {k}")
    required = _required_section_keys(_PROTOCOL_SECTIONS)
    given = set(_flatten_keys({s: proto.get(s, {}) for s in _PROTOCOL_SECTIONS}))
    for k in required:
        if k not in given:
            errors.append(f"missing key: {k}")
    for k in sorted(given - set(required)):
        errors.append(f"unknown key: {k}")
    if proto.get("protocol_id") and proto["protocol_id"] != path.stem:
        errors.append(f"protocol_id {proto['protocol_id']!r} must equal file name {path.stem!r}")
    if errors:
        raise ValueError(f"Invalid protocol {path}:\n  - " + "\n  - ".join(errors))


def validate_model(model_yaml: Dict[str, Any], path: Path) -> None:
    errors: List[str] = []
    if "model_id" not in model_yaml:
        errors.append("missing top-level key: model_id")
    elif model_yaml["model_id"] != path.stem:
        errors.append(f"model_id {model_yaml['model_id']!r} must equal file name {path.stem!r}")
    for k in model_yaml:
        if k not in ("model_id", "description", "model"):
            errors.append(f"unknown top-level key: {k} (training/eval settings belong in a protocol)")
    required = _required_section_keys(("model",))
    given = set(_flatten_keys({"model": model_yaml.get("model", {})}))
    for k in required:
        if k not in given:
            errors.append(f"missing key: {k}")
    for k in sorted(given - set(required)):
        errors.append(f"unknown key: {k}")
    if errors:
        raise ValueError(f"Invalid model config {path}:\n  - " + "\n  - ".join(errors))


def compose_experiment(protocol: str, model: str, seed: int) -> Dict[str, Any]:
    """Build a complete experiment dict from a protocol, a model and a seed."""
    proto_path = resolve_named_yaml(protocol, PROTOCOLS_DIR)
    model_path = resolve_named_yaml(model, MODELS_DIR)
    proto = _read_yaml(proto_path)
    model_yaml = _read_yaml(model_path)
    validate_protocol(proto, proto_path)
    validate_model(model_yaml, model_path)

    defaults = default_experiment_dict()
    cfg: Dict[str, Any] = {
        "experiment_id": f"{proto['protocol_id']}__{model_yaml['model_id']}__s{seed}",
        "protocol_id": proto["protocol_id"],
        "model_id": model_yaml["model_id"],
        "seed": int(seed),
        "dataset": proto["dataset"],
        "datasets_root": proto.get("datasets_root", defaults["datasets_root"]),
        "train_groups": list(proto["train_groups"]),
        "eval_split": proto["eval_split"],
        "model": deepcopy(model_yaml["model"]),
        "training": deepcopy(proto["training"]),
        "loss": deepcopy(proto["loss"]),
        "eval": deepcopy(proto["eval"]),
        "runtime": _deep_merge(defaults["runtime"], proto.get("runtime", {})),
        "_sources": {"protocol": str(proto_path), "model": str(model_path)},
    }
    if "split_file" in proto:
        cfg["split_file"] = proto["split_file"]
    return cfg


def protocol_run_dir(runs_root: str | Path, cfg: Dict[str, Any]) -> Path:
    """runs/<dataset>/<protocol_id>/<model_id>_s<seed>"""
    return Path(runs_root) / cfg["protocol_id"] / f"{cfg['model_id']}_s{cfg['seed']}"


# ---------------------------------------------------------------------------
# Git provenance
# ---------------------------------------------------------------------------

def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_state() -> Dict[str, Any]:
    """Commit, branch and whether tracked/untracked (non-ignored) files differ from HEAD."""
    status = _git("status", "--porcelain") or ""
    lines = [l for l in status.splitlines() if l.strip()]
    branch = (_git("rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None
    return {
        "git_commit": _git_commit(),
        "git_branch": branch,
        "git_dirty": bool(lines),
        "git_dirty_files": [l[3:] for l in lines],
    }


def write_git_patch(run_dir: str | Path) -> Optional[Path]:
    """Save uncommitted changes (tracked diff + untracked file contents) next to the run."""
    run_dir = Path(run_dir)
    diff = _git("diff", "HEAD", "--binary") or ""
    untracked = (_git("ls-files", "--others", "--exclude-standard") or "").split()
    for rel in untracked:
        # `git diff --no-index` exits 1 when the files differ, so don't use check_output.
        res = subprocess.run(
            ["git", "diff", "--no-index", "--binary", "/dev/null", rel],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        diff += res.stdout
    if not diff:
        return None
    patch = run_dir / "uncommitted.patch"
    patch.write_text(diff, encoding="utf-8")
    return patch


def apply_experiment_config(cfg: Dict[str, Any], *, run_dir: Optional[str] = None) -> None:
    """Patch function.config module globals from a nested experiment dict."""
    model = cfg.get("model", {})
    training = cfg.get("training", {})
    loss = cfg.get("loss", {})
    eval_cfg = cfg.get("eval", {})
    runtime = cfg.get("runtime", {})

    url = model.get("url", config_mod.URL)
    mert_tail = url.split("/")[-1]
    experiment_id = cfg.get("experiment_id", "experiment")

    config_mod.EXPERIMENT_ID = experiment_id
    config_mod.RUN_DIR = run_dir
    config_mod.SEED = int(cfg.get("seed", 42))
    config_mod.DATASETS_ROOT = str(
        cfg.get("datasets_root", config_mod.DATASETS_ROOT)
    )
    config_mod.DATASET = cfg.get("dataset", config_mod.DATASET)
    if "split_file" in cfg:
        config_mod.SPLIT_FILE = str(cfg["split_file"])

    config_mod.URL = url
    config_mod.MERT_SAMPLE_RATE = 24000 if "MERT" in url else 16000
    config_mod.FREEZE_ALL = bool(model.get("freeze_all", config_mod.FREEZE_ALL))
    config_mod.USE_FPT = bool(model.get("use_fpt", config_mod.USE_FPT))
    config_mod.FPT_LEVELS = int(model.get("fpt_levels", config_mod.FPT_LEVELS))
    config_mod.FPT_NUM_LAYERS = int(model.get("fpt_num_layers", config_mod.FPT_NUM_LAYERS))
    config_mod.FPT_NUM_HEADS = int(model.get("fpt_num_heads", config_mod.FPT_NUM_HEADS))
    config_mod.FPT_DROPOUT = float(model.get("fpt_dropout", config_mod.FPT_DROPOUT))
    fpt_style = str(model.get("fpt_style", "fpn")).lower()
    if fpt_style not in ("fpn", "unet"):
        raise ValueError("model.fpt_style must be fpn|unet, got %r" % fpt_style)
    config_mod.FPT_STYLE = fpt_style
    gate_mode = str(
        model.get("fpt_res_gate_mode", config_mod.FPT_RES_GATE_MODE)
    ).lower()
    if gate_mode not in ("learnable", "fixed"):
        raise ValueError(
            "model.fpt_res_gate_mode must be learnable|fixed, got %r" % gate_mode
        )
    config_mod.FPT_RES_GATE_MODE = gate_mode
    config_mod.FPT_RES_GATE_VALUE = float(
        model.get("fpt_res_gate_value", config_mod.FPT_RES_GATE_VALUE)
    )
    config_mod.USE_FPT_ONSET_BYPASS = bool(
        model.get("use_fpt_onset_bypass", config_mod.USE_FPT_ONSET_BYPASS)
    )
    if config_mod.USE_FPT_ONSET_BYPASS and not config_mod.USE_FPT:
        print("Warning: use_fpt_onset_bypass=True ignored because use_fpt=False")
    config_mod.USE_PN_HEAD_BYPASS = bool(
        model.get("use_pn_head_bypass", config_mod.USE_PN_HEAD_BYPASS)
    )
    if config_mod.USE_PN_HEAD_BYPASS and not config_mod.USE_FPT:
        print("Warning: use_pn_head_bypass=True ignored because use_fpt=False")

    config_mod.USE_PN_HEAD = bool(model.get("use_pn_head", config_mod.USE_PN_HEAD))
    config_mod.PN_HEAD_CONTEXT = int(model.get("pn_head_context", config_mod.PN_HEAD_CONTEXT))
    config_mod.PN_HEAD_HIDDEN = int(model.get("pn_head_hidden", config_mod.PN_HEAD_HIDDEN))
    config_mod.PN_HEAD_DROPOUT = float(model.get("pn_head_dropout", config_mod.PN_HEAD_DROPOUT))
    config_mod.PN_HEAD_USE_PLUCK_GATE = bool(
        model.get("pn_head_use_pluck_gate", config_mod.PN_HEAD_USE_PLUCK_GATE)
    )
    config_mod.PN_HEAD_USE_ONSET_GATE = bool(
        model.get("pn_head_use_onset_gate", config_mod.PN_HEAD_USE_ONSET_GATE)
    )
    config_mod.PN_FUSION_ALPHA = float(model.get("pn_fusion_alpha", config_mod.PN_FUSION_ALPHA))
    config_mod.USE_NOTE_HEAD = bool(model.get("use_note_head", False))
    config_mod.NOTE_HEAD_HIDDEN = int(model.get("note_head_hidden", config_mod.NOTE_HEAD_HIDDEN))
    config_mod.NOTE_HEAD_DROPOUT = float(model.get("note_head_dropout", config_mod.NOTE_HEAD_DROPOUT))
    nh_bc = str(model.get("note_head_broadcast", "segment")).lower()
    if nh_bc not in ("segment", "onset"):
        raise ValueError("model.note_head_broadcast must be segment|onset, got %r" % nh_bc)
    config_mod.NOTE_HEAD_BROADCAST = nh_bc
    nh_seg = str(model.get("note_head_train_segments", "gt")).lower()
    if nh_seg not in ("gt", "pred", "mix"):
        raise ValueError("model.note_head_train_segments must be gt|pred|mix, got %r" % nh_seg)
    config_mod.NOTE_HEAD_TRAIN_SEGMENTS = nh_seg
    config_mod.NOTE_HEAD_LOSS_WEIGHT = float(
        model.get("note_head_loss_weight", config_mod.NOTE_HEAD_LOSS_WEIGHT)
    )
    config_mod.NOTE_HEAD_PITCH = bool(model.get("note_head_pitch", False))
    config_mod.NOTE_HEAD_CTX = bool(model.get("note_head_ctx", False))
    nh_dec = str(model.get("note_head_decision", "add")).lower()
    if nh_dec not in ("add", "onset_replace"):
        raise ValueError("model.note_head_decision must be add|onset_replace, got %r" % nh_dec)
    config_mod.NOTE_HEAD_DECISION = nh_dec

    config_mod.BATCH_SIZE = int(training.get("batch_size", config_mod.BATCH_SIZE))
    config_mod.EARLY_STOPPING = int(training.get("early_stopping", config_mod.EARLY_STOPPING))
    config_mod.ENABLE_EARLY_STOPPING = bool(
        training.get("enable_early_stopping", config_mod.ENABLE_EARLY_STOPPING)
    )
    config_mod.BEST_CHECKPOINT_METRIC = str(
        training.get("best_checkpoint_metric", config_mod.BEST_CHECKPOINT_METRIC)
    )
    config_mod.USE_FIXED_OPTIMIZER_SCHEDULER = bool(
        training.get(
            "use_fixed_optimizer_scheduler",
            config_mod.USE_FIXED_OPTIMIZER_SCHEDULER,
        )
    )
    config_mod.SCHEDULER_ETA_MIN_RATIO = float(
        training.get("scheduler_eta_min_ratio", config_mod.SCHEDULER_ETA_MIN_RATIO)
    )

    config_mod.PITCH_LOSS_WEIGHT = float(loss.get("pitch_weight", config_mod.PITCH_LOSS_WEIGHT))
    config_mod.ONSET_LOSS_WEIGHT = float(loss.get("onset_weight", config_mod.ONSET_LOSS_WEIGHT))
    config_mod.PN_HEAD_LOSS_WEIGHT = float(
        loss.get("pn_head_weight", config_mod.PN_HEAD_LOSS_WEIGHT)
    )
    config_mod.PN_HEAD_POS_WEIGHT = float(
        loss.get("pn_head_pos_weight", config_mod.PN_HEAD_POS_WEIGHT)
    )

    config_mod.EVAL_ONSET_THRESHOLD = float(
        eval_cfg.get("onset_threshold", config_mod.EVAL_ONSET_THRESHOLD)
    )
    config_mod.EVAL_FRAME_THRESHOLD = float(
        eval_cfg.get("frame_threshold", config_mod.EVAL_FRAME_THRESHOLD)
    )
    config_mod.EVAL_ONSET_TOLERANCE = float(
        eval_cfg.get("onset_tolerance", config_mod.EVAL_ONSET_TOLERANCE)
    )
    config_mod.EVAL_EVENT_GAP_SECONDS = float(
        eval_cfg.get("event_gap_seconds", config_mod.EVAL_EVENT_GAP_SECONDS)
    )
    config_mod.THRESHOLD_SWEEP_VALUES = list(
        eval_cfg.get("threshold_sweep_values", config_mod.THRESHOLD_SWEEP_VALUES)
    )
    config_mod.THRESHOLD_SWEEP_EVERY_EPOCH = bool(
        eval_cfg.get("threshold_sweep_every_epoch", config_mod.THRESHOLD_SWEEP_EVERY_EPOCH)
    )
    focus = eval_cfg.get("threshold_sweep_focus_classes", config_mod.THRESHOLD_SWEEP_FOCUS_CLASSES)
    config_mod.THRESHOLD_SWEEP_FOCUS_CLASSES = None if focus is None else list(focus)

    config_mod.FAILURE_INSPECTION = bool(
        eval_cfg.get("failure_inspection", config_mod.FAILURE_INSPECTION)
    )
    config_mod.FAILURE_FRAME_F1_MIN = float(
        eval_cfg.get("failure_frame_f1_min", config_mod.FAILURE_FRAME_F1_MIN)
    )
    config_mod.FAILURE_EVENT_F1_MAX = float(
        eval_cfg.get("failure_event_f1_max", config_mod.FAILURE_EVENT_F1_MAX)
    )
    config_mod.FAILURE_MAX_PLOTS_PER_CLASS = int(
        eval_cfg.get("failure_max_plots_per_class", config_mod.FAILURE_MAX_PLOTS_PER_CLASS)
    )
    config_mod.FAILURE_FOCUS_CLASSES = list(
        eval_cfg.get("failure_focus_classes", config_mod.FAILURE_FOCUS_CLASSES)
    )

    tremolo_suppress = eval_cfg.get("tremolo_onset_suppress", {})
    if isinstance(tremolo_suppress, bool):
        config_mod.EVAL_TREMOLO_ONSET_SUPPRESS = bool(tremolo_suppress)
        config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_PITCH_THRESHOLD = float(
            eval_cfg.get(
                "tremolo_onset_suppress_pitch_threshold",
                config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_PITCH_THRESHOLD,
            )
        )
        config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_ALIGN_LOOKBACK = int(
            eval_cfg.get(
                "tremolo_onset_suppress_align_lookback_frames",
                config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_ALIGN_LOOKBACK,
            )
        )
    else:
        config_mod.EVAL_TREMOLO_ONSET_SUPPRESS = bool(
            tremolo_suppress.get("enabled", config_mod.EVAL_TREMOLO_ONSET_SUPPRESS)
        )
        config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_PITCH_THRESHOLD = float(
            tremolo_suppress.get(
                "pitch_threshold",
                config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_PITCH_THRESHOLD,
            )
        )
        config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_ALIGN_LOOKBACK = int(
            tremolo_suppress.get(
                "align_lookback_frames",
                config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_ALIGN_LOOKBACK,
            )
        )

    config_mod.USE_VISDOM = bool(runtime.get("use_visdom", config_mod.USE_VISDOM))
    config_mod.saveName = f"{experiment_id}_{mert_tail}"

    if runtime.get("cuda_device") is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(runtime["cuda_device"])

    if _is_eg_solo_dataset(config_mod.DATASET):
        apply_eg_solo_dataset_overrides(cfg)
    elif _is_huqin_dataset(config_mod.DATASET):
        apply_huqin_dataset_overrides(cfg)


def _is_eg_solo_dataset(dataset: str) -> bool:
    name = str(dataset).replace("\\", "/").rstrip("/")
    return name == "EG_Solo" or name.endswith("/EG_Solo") or _is_goat_dataset(dataset)  # GOAT uses the EG-Solo layout


def _is_goat_dataset(dataset: str) -> bool:
    return str(dataset).replace("\\", "/").rstrip("/").split("/")[-1] == "GOAT"


def _is_huqin_dataset(dataset: str) -> bool:
    name = str(dataset).replace("\\", "/").rstrip("/")
    return name == "CCOM-HuQin" or name.endswith("/CCOM-HuQin")


def apply_huqin_dataset_overrides(cfg: Dict[str, Any]) -> None:
    """Switch label geometry / metric names to CCOM-HuQin (10 techniques, MIDI 50-103)."""
    import config_huqin as hq
    import fit as fit_mod
    import metrics_ipt

    config_mod.NUM_LABELS = hq.NUM_LABELS
    config_mod.MIN_MIDI = hq.MIN_MIDI
    config_mod.MAX_MIDI = hq.MAX_MIDI
    config_mod.BATCH_SIZE = int(cfg.get("training", {}).get("batch_size", hq.BATCH_SIZE))
    if not getattr(config_mod, "SPLIT_FILE", None):
        config_mod.SPLIT_FILE = str(cfg.get("split_file", hq.SPLIT_FILE))
    config_mod.USE_PN_HEAD = False
    config_mod.USE_PN_HEAD_BYPASS = False
    config_mod.EVAL_TREMOLO_ONSET_SUPPRESS = False
    config_mod.FAILURE_FOCUS_CLASSES = [6, 7]
    metrics_ipt.NUM_LABELS = hq.NUM_LABELS
    metrics_ipt.IPT_NAMES = list(hq.HUQIN_CLASSES)
    fit_mod.NUM_LABELS = hq.NUM_LABELS
    fit_mod.MIN_MIDI = hq.MIN_MIDI
    fit_mod.MAX_MIDI = hq.MAX_MIDI
    print("[dataset] CCOM-HuQin overrides: NUM_LABELS=%d MIN_MIDI=%d MAX_MIDI=%d split=%s"
          % (config_mod.NUM_LABELS, config_mod.MIN_MIDI, config_mod.MAX_MIDI, config_mod.SPLIT_FILE))


def apply_eg_solo_dataset_overrides(cfg: Dict[str, Any]) -> None:
    """
    Switch label geometry / metrics names to EG_Solo (9 techniques, MIDI 52-98).
    Keeps satellite modules (fit, metrics_ipt) in sync with mutated config globals.
    """
    if _is_goat_dataset(config_mod.DATASET):
        import config_goat as eg
        import load_data_eg_solo as ld

        ld.NUM_LABELS, ld.MIN_MIDI, ld.MAX_MIDI = eg.NUM_LABELS, eg.MIN_MIDI, eg.MAX_MIDI
    else:
        import config_eg_solo as eg
    import fit as fit_mod
    import metrics_ipt

    config_mod.NUM_LABELS = eg.NUM_LABELS
    config_mod.MIN_MIDI = eg.MIN_MIDI
    config_mod.MAX_MIDI = eg.MAX_MIDI
    config_mod.BATCH_SIZE = int(cfg.get("training", {}).get("batch_size", eg.BATCH_SIZE))
    if not getattr(config_mod, "SPLIT_FILE", None):
        config_mod.SPLIT_FILE = str(cfg.get("split_file", eg.SPLIT_FILE))

    # EG_Solo has no PN head / guzheng tremolo semantics by default.
    config_mod.USE_PN_HEAD = False
    config_mod.USE_PN_HEAD_BYPASS = False
    config_mod.EVAL_TREMOLO_ONSET_SUPPRESS = False
    if "failure_focus_classes" not in cfg.get("eval", {}):
        config_mod.FAILURE_FOCUS_CLASSES = [4, 6, 8]

    metrics_ipt.NUM_LABELS = eg.NUM_LABELS
    metrics_ipt.IPT_NAMES = list(eg.EG_TECHNIQUES)
    fit_mod.NUM_LABELS = eg.NUM_LABELS
    fit_mod.MIN_MIDI = eg.MIN_MIDI
    fit_mod.MAX_MIDI = eg.MAX_MIDI

    print(
        "[dataset] %s overrides: NUM_LABELS=%d MIN_MIDI=%d MAX_MIDI=%d split=%s"
        % (
            eg.DATASET_ID,
            config_mod.NUM_LABELS,
            config_mod.MIN_MIDI,
            config_mod.MAX_MIDI,
            config_mod.SPLIT_FILE,
        )
    )


def build_run_dir(cfg: Dict[str, Any], runs_root: str | Path = DEFAULT_RUNS_ROOT) -> Path:
    """Create a unique run directory under runs/guzheng/{date}_{experiment_id}."""
    runs_root = Path(runs_root)
    experiment_id = cfg.get("experiment_id", "experiment")
    date_prefix = datetime.now().strftime("%Y-%m-%d")
    base = runs_root / f"{date_prefix}_{experiment_id}"
    run_dir = base
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = runs_root / f"{date_prefix}_{experiment_id}_{suffix:02d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _write_json_atomic(path: Path, obj: Dict[str, Any]) -> None:
    """Write JSON via a temp file + rename so a kill mid-write cannot corrupt it."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def snapshot_run(
    cfg: Dict[str, Any],
    run_dir: str | Path,
    source_config_path: Optional[str | Path],
    argv: Optional[List[str]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Write config snapshot, fully resolved config, git provenance and run_meta.json.

    - config.yaml: the source YAML (legacy --config) or the composed experiment
      (protocol mode). test.py reloads this file.
    - resolved_config.yaml: every effective setting after merging defaults.
    - uncommitted.patch: only when the working tree is dirty.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    snapshot_path = run_dir / "config.yaml"
    clean_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    if source_config_path is not None:
        shutil.copy2(source_config_path, snapshot_path)
    else:
        with snapshot_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(clean_cfg, f, sort_keys=False, allow_unicode=True)
    with (run_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(clean_cfg, f, sort_keys=False, allow_unicode=True)

    git = git_state()
    patch = write_git_patch(run_dir) if git["git_dirty"] else None

    meta = {
        "experiment_id": cfg.get("experiment_id"),
        "protocol_id": cfg.get("protocol_id"),
        "model_id": cfg.get("model_id"),
        "seed": cfg.get("seed"),
        "dataset": cfg.get("dataset"),
        "started_at": datetime.now().isoformat(),
        "source_config": (
            str(Path(source_config_path).resolve()) if source_config_path is not None else None
        ),
        "sources": cfg.get("_sources"),
        "run_dir": str(run_dir.resolve()),
        "command": " ".join(argv) if argv else None,
        "hostname": os.uname().nodename,
        "pid": os.getpid(),
        **git,
        "uncommitted_patch": patch.name if patch else None,
        "status": "running",
    }
    if extra_meta:
        meta.update(extra_meta)
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        # Resume: keep history of earlier launches.
        with meta_path.open(encoding="utf-8") as f:
            prev = json.load(f)
        meta["previous_launches"] = prev.pop("previous_launches", []) + [prev]
    _write_json_atomic(meta_path, meta)
    return meta_path


def finalize_run_meta(run_dir: str | Path, **extra: Any) -> None:
    meta_path = Path(run_dir) / "run_meta.json"
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        with meta_path.open(encoding="utf-8") as f:
            meta = json.load(f)
    meta.update(extra)
    meta["finished_at"] = datetime.now().isoformat()
    meta["status"] = extra.get("status", "finished")
    _write_json_atomic(meta_path, meta)


def find_best_checkpoint(run_dir: str | Path) -> Optional[Path]:
    """Return the newest best_e_* checkpoint under a run directory."""
    run_dir = Path(run_dir)
    candidates = sorted(run_dir.glob("best_e_*"), key=lambda p: p.stat().st_mtime)
    if candidates:
        return candidates[-1]
    legacy = sorted(run_dir.glob("checkpoints/best_e_*"), key=lambda p: p.stat().st_mtime)
    return legacy[-1] if legacy else None


def parse_checkpoint_epoch(checkpoint_path: str | Path) -> Optional[int]:
    """Parse training epoch from a filename like best_e_625."""
    name = Path(checkpoint_path).name
    if name.startswith("best_e_"):
        try:
            return int(name.split("_e_")[-1])
        except ValueError:
            return None
    return None


def load_metrics_jsonl(metrics_path: str | Path) -> List[Dict[str, Any]]:
    path = Path(metrics_path)
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def checkpoint_score_from_record(rec: Dict[str, Any], metric: str) -> float:
    """Recompute checkpoint selection score from a metrics jsonl record."""
    ipt = float(rec.get("legacy_ipt_frame_f1", rec.get("ipt_frame_f1", 0.0)))
    pitch = float(rec.get("legacy_pitch_frame_f1", rec.get("pitch_frame_f1", 0.0)))
    pn_f = float(rec.get("pn_frame_f1", 0.0))
    pn_e = float(rec.get("pn_event_f1", 0.0))
    onset = float(rec.get("onset_peak_f1", 0.0))
    m = metric.lower()
    if m == "pitch":
        return pitch
    if m == "combined":
        return (ipt + pitch + pn_f + pn_e) / 4.0
    if m == "combined_onset":
        return (ipt + pitch + pn_f + pn_e + onset) / 5.0
    if m == "pn_frame":
        return (ipt + pitch + 2.0 * pn_f) / 4.0
    if m == "ipt":
        return ipt
    return ipt


def resume_training_state_from_jsonl(
    metrics_path: str | Path,
    metric: str,
) -> tuple[int, float, int, Optional[int]]:
    """
    Derive resume loop state from ipt_metrics.jsonl under the given metric.

    Returns:
        start_epoch — continue training from this epoch (last logged + 1)
        best_acc — best score seen so far under `metric`
        last_best_epoch — epoch of that best score (for early stopping)
        best_record_epoch — same as last_best_epoch when metrics exist
    """
    rows = load_metrics_jsonl(metrics_path)
    if not rows:
        return 1, 0.0, 1, None

    best_row = max(rows, key=lambda r: checkpoint_score_from_record(r, metric))
    best_acc = checkpoint_score_from_record(best_row, metric)
    last_best_epoch = int(best_row["epoch"])
    start_epoch = int(rows[-1]["epoch"]) + 1
    return start_epoch, best_acc, last_best_epoch, last_best_epoch


def resolve_config_for_run(run_dir: str | Path) -> Dict[str, Any]:
    """Load experiment config from a run directory snapshot."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"No config.yaml in run directory: {run_dir}")
    return load_experiment_config(config_path)


def load_sslnet_state_dict(model, checkpoint_path: str | Path) -> None:
    """
    Load weights into SSLNet. Allows partial load when checkpoint lacks pn_head.*
    (e.g. finetune from FPT-only run with use_pn_head=true in config).
    """
    checkpoint_path = Path(checkpoint_path)
    state = torch.load(checkpoint_path, map_location="cpu")
    model_state = model.state_dict()
    missing = [k for k in model_state if k not in state]
    unexpected = [k for k in state if k not in model_state]
    if missing and all(k.startswith("pn_head.") for k in missing):
        model.load_state_dict(state, strict=False)
        print(
            "Loaded checkpoint with randomly initialized PN head "
            "(%d missing keys: %s...)"
            % (len(missing), ", ".join(missing[:3]))
        )
        if unexpected:
            print("Unexpected keys ignored: %s" % unexpected[:5])
        return
    model.load_state_dict(state, strict=True)
