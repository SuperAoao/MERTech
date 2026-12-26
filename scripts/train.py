#!/usr/bin/env python3
"""Train Guzheng IPT model from a YAML experiment config."""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    REPO_ROOT,
    apply_experiment_config,
    build_run_dir,
    compose_experiment,
    defaulted_keys,
    finalize_run_meta,
    git_state,
    protocol_run_dir,
    find_best_checkpoint,
    load_experiment_config,
    load_sslnet_state_dict,
    parse_checkpoint_epoch,
    resume_training_state_from_jsonl,
    snapshot_run,
    _is_eg_solo_dataset,
    _is_goat_dataset,
    _is_huqin_dataset,
)
from fit import Trainer  # noqa: E402
from lib import Data2Torch2  # noqa: E402
from load_data import load  # noqa: E402
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    import os

    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_weight(Ytr: np.ndarray) -> torch.Tensor:
    mp = Ytr[:].sum(0).sum(0)
    mmp = mp.astype(np.float32) / mp.sum()
    with np.errstate(divide="ignore"):
        cc = ((mmp.mean() / mmp) * ((1 - mmp) / (1 - mmp.mean()))) ** 0.3
    # A class with no training frame would get an infinite weight (inf * 0 = NaN loss).
    # The weight only multiplies positive frames, so any finite value is equivalent.
    cc[mp == 0] = 1.0
    return torch.from_numpy(cc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MERTech Guzheng IPT model")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Legacy: path to a single experiment YAML (missing keys fall back to "
        "function/config.py). Prefer --protocol/--model/--seed.",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        default=None,
        help="Protocol name in configs/protocols/ (or a YAML path). Must set every "
        "training/loss/eval key; nothing falls back to config.py.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name in configs/models/ (or a YAML path). Architecture only.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed (protocol mode)")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Protocol mode: allow launching with uncommitted changes "
        "(they are saved to uncommitted.patch in the run dir).",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Override run output directory (default: auto under runs/guzheng/)",
    )
    parser.add_argument(
        "--runs-root",
        type=str,
        default=None,
        help="Root directory for auto-generated run folders "
        "(default: runs/guzheng or runs/eg_solo by dataset)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training in an existing --run-dir (loads checkpoint, continues epoch counter)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path for --resume (default: newest best_e_* in run-dir)",
    )
    parser.add_argument(
        "--no-test",
        action="store_true",
        help="Skip automatic post-training test (default: run scripts/test.py --run <run_dir>)",
    )
    return parser.parse_args()


def load_guzheng_arrays(cfg: dict | None = None):
    """
    Load Guzheng train + eval arrays.

    cfg keys (optional):
      train_groups: list of label folder names (default ["train"])
      eval_split: folder used for checkpoint selection (default "validation")
    """
    cfg = cfg or {}
    dataset_root = config_mod.dataset_dir()
    wav_dir = os.path.join(dataset_root, "data")
    csv_dir = os.path.join(dataset_root, "labels")

    train_groups = cfg.get("train_groups", ["train"])
    if isinstance(train_groups, str):
        train_groups = [g.strip() for g in train_groups.split(",") if g.strip()]
    eval_split = str(cfg.get("eval_split", "validation"))
    if eval_split in ("val",):
        eval_split = "validation"
    if eval_split not in ("train", "validation", "test"):
        raise ValueError(
            "Guzheng eval_split must be train|validation|test, got %r" % eval_split
        )

    print(
        "[dataset] Guzheng root=%s train_groups=%s eval_split=%s (ckpt selection)"
        % (dataset_root, train_groups, eval_split)
    )
    Xtr, Ytr, Ytr_p, Ytr_o, avg, std = load(wav_dir, csv_dir, list(train_groups))
    # Padded chunks so the training val DataLoader can batch like validation.
    Xva, Yva, Yva_p, Yva_o, _, _ = load(
        wav_dir, csv_dir, [eval_split], avg, std, pad_chunks=True
    )
    return Xtr, Ytr, Ytr_p, Ytr_o, Xva, Yva, Yva_p, Yva_o


def resolve_eg_solo_split_path(cfg: dict) -> str:
    split_path = getattr(config_mod, "SPLIT_FILE", None) or cfg.get(
        "split_file",
        "data/splits/eg_solo/eg_solo_train_test_13.json",
    )
    split_path = str(split_path)
    if not os.path.isabs(split_path):
        split_path = str(REPO_ROOT / split_path)
    return split_path


def load_eg_solo_arrays(cfg: dict):
    from load_data_eg_solo import load_eg_solo_split

    split_path = resolve_eg_solo_split_path(cfg)
    root = config_mod.dataset_dir()
    if not os.path.isabs(root):
        root = str(REPO_ROOT / root)
    # No held-out validation: former val is in train; checkpoint selection uses test.
    eval_split = str(cfg.get("eval_split", "test"))
    if eval_split not in ("test", "validation", "val", "train"):
        raise ValueError("EG_Solo eval_split must be test|validation|train, got %r" % eval_split)
    print(
        "[dataset] EG_Solo root=%s split=%s eval_split=%s (ckpt selection)"
        % (root, split_path, eval_split)
    )
    Xtr, Ytr, Ytr_p, Ytr_o = load_eg_solo_split(
        "train", split_path=split_path, root=root, pad_chunks=True
    )
    Xva, Yva, Yva_p, Yva_o = load_eg_solo_split(
        eval_split, split_path=split_path, root=root, pad_chunks=True
    )
    return Xtr, Ytr, Ytr_p, Ytr_o, Xva, Yva, Yva_p, Yva_o


def load_huqin_arrays(cfg: dict):
    from load_data_huqin import load_huqin_split

    split_path = str(cfg.get("split_file") or config_mod.SPLIT_FILE)
    eval_split = str(cfg.get("eval_split", "validation"))
    print("[dataset] CCOM-HuQin split=%s eval_split=%s (ckpt selection)" % (split_path, eval_split))
    Xtr, Ytr, Ytr_p, Ytr_o = load_huqin_split("train", split_path, pad_chunks=True)
    Xva, Yva, Yva_p, Yva_o = load_huqin_split(eval_split, split_path, pad_chunks=True)
    return Xtr, Ytr, Ytr_p, Ytr_o, Xva, Yva, Yva_p, Yva_o


def default_runs_root_for_dataset(dataset: str) -> Path:
    if _is_goat_dataset(dataset):
        return REPO_ROOT / "runs" / "goat"
    if _is_eg_solo_dataset(dataset):
        return REPO_ROOT / "runs" / "eg_solo"
    if _is_huqin_dataset(dataset):
        return REPO_ROOT / "runs" / "huqin"
    return REPO_ROOT / "runs" / "guzheng"


def run_post_train_test(run_dir: Path) -> int:
    """Evaluate the run's best checkpoint on the test split. Returns process exit code."""
    test_py = ROOT / "scripts" / "test.py"
    cmd = [sys.executable, str(test_py), "--run", str(run_dir)]
    print("[post-train] " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(ROOT))
    return int(result.returncode)


_TERM_SIGNALS = (signal.SIGTERM, signal.SIGHUP)


def _ignore_termination_signals() -> None:
    """Shield cleanup (writing run_meta) from a second SIGTERM/SIGHUP."""
    for sig in _TERM_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)


def _install_termination_handler() -> None:
    """Turn SIGTERM/SIGHUP into SystemExit in the main process so run_meta gets 'killed'."""
    main_pid = os.getpid()

    def _handler(signum, _frame):
        if os.getpid() != main_pid:  # DataLoader worker
            os._exit(128 + signum)
        _ignore_termination_signals()  # one-shot: later signals must not interrupt cleanup
        raise SystemExit(128 + signum)

    for sig in _TERM_SIGNALS:
        signal.signal(sig, _handler)


def main() -> None:
    args = parse_args()
    protocol_mode = args.protocol is not None or args.model is not None
    if protocol_mode:
        if args.config:
            raise ValueError("Use either --config or --protocol/--model/--seed, not both")
        if not (args.protocol and args.model and args.seed is not None):
            raise ValueError("Protocol mode needs --protocol, --model and --seed")
        cfg = compose_experiment(args.protocol, args.model, args.seed)
        config_path = None
        extra_meta = {"config_mode": "protocol"}
    else:
        config_path = Path(
            args.config or (REPO_ROOT / "configs" / "fpt_combined_pn.yaml")
        ).resolve()
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        if args.seed is not None:
            raise ValueError("--seed is only for protocol mode; set seed: in the YAML")
        cfg = load_experiment_config(config_path)
        with config_path.open(encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f) or {}
        fell_back = defaulted_keys(raw_cfg)
        if fell_back:
            print(
                "[config] WARNING: %d keys not set in %s, taken from function/config.py "
                "defaults (see resolved_config.yaml): %s"
                % (len(fell_back), config_path.name, ", ".join(fell_back))
            )
        extra_meta = {"config_mode": "legacy", "defaulted_keys": fell_back}

    training = cfg["training"]
    runs_root = args.runs_root or str(
        default_runs_root_for_dataset(str(cfg.get("dataset", "Guzheng_Tech99")))
    )

    git = git_state()
    if protocol_mode and git["git_dirty"] and not args.allow_dirty:
        raise SystemExit(
            "Refusing to start a protocol run with uncommitted changes:\n  "
            + "\n  ".join(git["git_dirty_files"][:20])
            + "\nCommit first, or pass --allow-dirty (changes go to uncommitted.patch)."
        )

    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
    elif protocol_mode:
        run_dir = protocol_run_dir(runs_root, cfg).resolve()
        if run_dir.exists() and not args.resume:
            raise SystemExit(
                f"Run dir already exists: {run_dir}\n"
                "Use --resume to continue it, or a different seed/model/protocol."
            )
        if args.resume and not run_dir.exists():
            raise FileNotFoundError(f"--resume but no run dir at {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        if args.resume:
            raise ValueError("--resume requires --run-dir pointing to an existing run")
        run_dir = build_run_dir(cfg, runs_root=runs_root)

    apply_experiment_config(cfg, run_dir=str(run_dir))
    snapshot_run(cfg, run_dir, config_path, argv=sys.argv, extra_meta=extra_meta)
    set_seed(config_mod.SEED)
    _install_termination_handler()
    try:
        test_rc = _train(args, cfg, training, run_dir)
    except BaseException as exc:  # noqa: BLE001 - record any abnormal end, then re-raise
        # E.g. BrokenPipeError when the launcher's tee dies, followed by a SIGTERM:
        # the second signal must not abort the status write below.
        _ignore_termination_signals()
        status = "killed" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        finalize_run_meta(run_dir, status=status, error=repr(exc))
        raise
    if test_rc:
        raise SystemExit(test_rc)


def _truncate_metrics_after(metrics_path: Path, epoch: int) -> int:
    """Drop ipt_metrics.jsonl rows with epoch > `epoch`; return how many were dropped."""
    if not metrics_path.exists():
        return 0
    keep, dropped = [], 0
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row_epoch = int(json.loads(line).get("epoch", 0))
        except (json.JSONDecodeError, ValueError, TypeError):
            dropped += 1  # partial line from a kill mid-write
            continue
        if row_epoch > epoch:
            dropped += 1
        else:
            keep.append(line)
    if dropped:
        tmp = metrics_path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(l + "\n" for l in keep), encoding="utf-8")
        os.replace(tmp, metrics_path)
    return dropped


def _train(args, cfg, training, run_dir: Path) -> int:
    """Train (and optionally test). Returns the post-train test exit code (0 if skipped)."""

    metrics_path = run_dir / "ipt_metrics.jsonl"
    start_epoch = 1
    resume_best_acc = 0.0
    resume_last_best_epoch = 1
    resume_ckpt: Path | None = None
    resume_state: dict | None = None
    last_pt = run_dir / Trainer.LAST_CHECKPOINT_NAME

    if args.resume and not args.checkpoint and last_pt.exists():
        # Exact resume: weights, optimizer/scheduler, early-stop state, RNG.
        resume_state = torch.load(last_pt, map_location="cpu")
        start_epoch = int(resume_state["epoch"]) + 1
        dropped = _truncate_metrics_after(metrics_path, int(resume_state["epoch"]))
        print(
            "[resume] %s: epoch %d, best_acc=%.4f (epoch %d); dropped %d metrics rows "
            "logged after it (they will be recomputed)"
            % (last_pt, resume_state["epoch"], resume_state["best_acc"],
               resume_state["last_best_epoch"], dropped)
        )
        if start_epoch > int(training["max_epochs"]):
            raise ValueError(
                "last.pt is at epoch %d but max_epochs=%d; increase max_epochs to resume."
                % (start_epoch - 1, int(training["max_epochs"]))
            )
    elif args.resume:
        print(
            "[resume] WARNING: no %s (or --checkpoint given): approximate resume. "
            "Weights come from the checkpoint file (normally the BEST epoch, not the "
            "last one); optimizer, scheduler and RNG state start fresh."
            % Trainer.LAST_CHECKPOINT_NAME
        )
        resume_ckpt = (
            Path(args.checkpoint).resolve()
            if args.checkpoint
            else find_best_checkpoint(run_dir)
        )
        if resume_ckpt is None or not resume_ckpt.exists():
            raise FileNotFoundError(
                "No checkpoint to resume from in %s (pass --checkpoint)" % run_dir
            )
        start_epoch, resume_best_acc, resume_last_best_epoch, best_metric_epoch = (
            resume_training_state_from_jsonl(
                metrics_path, config_mod.BEST_CHECKPOINT_METRIC
            )
        )
        ckpt_epoch = parse_checkpoint_epoch(resume_ckpt)
        print(
            "[resume] checkpoint=%s  metrics_log=%s"
            % (resume_ckpt, metrics_path if metrics_path.exists() else "none")
        )
        if best_metric_epoch is not None and ckpt_epoch is not None:
            expected_ckpt_epoch = best_metric_epoch - 1
            if ckpt_epoch != expected_ckpt_epoch:
                print(
                    "Warning: checkpoint epoch (%d) != best epoch under %s (%d); "
                    "early-stop state follows jsonl, weights follow checkpoint file."
                    % (
                        ckpt_epoch,
                        config_mod.BEST_CHECKPOINT_METRIC,
                        best_metric_epoch,
                    )
                )
        if start_epoch > int(training["max_epochs"]):
            raise ValueError(
                "Metrics log ends at epoch %d but max_epochs=%d; increase max_epochs to resume."
                % (start_epoch - 1, int(training["max_epochs"]))
            )

    out_model_fn = str(run_dir)
    if not out_model_fn.endswith(os.sep):
        out_model_fn += os.sep

    if _is_eg_solo_dataset(config_mod.DATASET):
        Xtr, Ytr, Ytr_p, Ytr_o, Xva, Yva, Yva_p, Yva_o = load_eg_solo_arrays(cfg)
    elif _is_huqin_dataset(config_mod.DATASET):
        Xtr, Ytr, Ytr_p, Ytr_o, Xva, Yva, Yva_p, Yva_o = load_huqin_arrays(cfg)
    else:
        Xtr, Ytr, Ytr_p, Ytr_o, Xva, Yva, Yva_p, Yva_o = load_guzheng_arrays(cfg)
    print("finishing data loading...")

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )
    Xtrs = processor(Xtr, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt")
    Xvas = processor(Xva, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt")

    t_kwargs = {
        "batch_size": config_mod.BATCH_SIZE,
        "num_workers": 2,
        "pin_memory": True,
        "drop_last": True,
    }
    v_kwargs = {"batch_size": 1, "num_workers": 2, "pin_memory": True}
    tr_loader = torch.utils.data.DataLoader(
        Data2Torch2([Xtrs["input_values"], Ytr, Ytr_p, Ytr_o]),
        shuffle=True,
        **t_kwargs,
    )
    va_loader = torch.utils.data.DataLoader(
        Data2Torch2([Xvas["input_values"], Yva, Yva_p, Yva_o]),
        **v_kwargs,
    )
    print("finishing data building...")

    print(
        "[experiment] id=%s run_dir=%s"
        % (config_mod.EXPERIMENT_ID, run_dir)
    )
    fpt_extra = ""
    if config_mod.USE_FPT:
        fpt_extra = (
            " | levels=%d layers=%d heads=%d dropout=%s"
            % (
                config_mod.FPT_LEVELS,
                config_mod.FPT_NUM_LAYERS,
                config_mod.FPT_NUM_HEADS,
                config_mod.FPT_DROPOUT,
            )
        )
    print(
        "[FPT] enabled=%s%s | onset_bypass=%s | pn_head_bypass=%s | "
        "res_gate=%s | early_stop=%s best_metric=%s"
        % (
            config_mod.USE_FPT,
            fpt_extra,
            config_mod.USE_FPT_ONSET_BYPASS and config_mod.USE_FPT,
            config_mod.USE_PN_HEAD_BYPASS and config_mod.USE_FPT,
            (
                "learnable(tanh)"
                if config_mod.FPT_RES_GATE_MODE == "learnable"
                else "fixed(%.3f)" % config_mod.FPT_RES_GATE_VALUE
            ),
            config_mod.ENABLE_EARLY_STOPPING,
            config_mod.BEST_CHECKPOINT_METRIC,
        )
    )
    print(
        "[optimizer] fixed_optimizer_scheduler=%s | scheduler_eta_min_ratio=%.4f"
        % (
            config_mod.USE_FIXED_OPTIMIZER_SCHEDULER,
            config_mod.SCHEDULER_ETA_MIN_RATIO,
        )
    )
    if config_mod.USE_PN_HEAD:
        print(
            "[PN head] context=%d hidden=%d fusion_alpha=%.2f "
            "loss_weight=%.2f pos_weight=%.1f pluck_gate=%s bypass_fpt=%s"
            % (
                config_mod.PN_HEAD_CONTEXT,
                config_mod.PN_HEAD_HIDDEN,
                config_mod.PN_FUSION_ALPHA,
                config_mod.PN_HEAD_LOSS_WEIGHT,
                config_mod.PN_HEAD_POS_WEIGHT,
                config_mod.PN_HEAD_USE_PLUCK_GATE,
                config_mod.USE_PN_HEAD_BYPASS and config_mod.USE_FPT,
            )
        )

    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    if resume_state is not None:
        model.load_state_dict(resume_state["model"], strict=True)
    elif args.resume and resume_ckpt is not None:
        load_sslnet_state_dict(model, resume_ckpt)
    print(model)

    inverse_feq = get_weight(Ytr.transpose(0, 2, 1))
    trainer = Trainer(
        model,
        float(training["lr"]),
        int(training["max_epochs"]),
        out_model_fn,
        validation_interval=int(training["validation_interval"]),
        save_interval=int(training["save_interval"]),
    )
    trainer.fit(
        tr_loader,
        va_loader,
        inverse_feq,
        start_epoch=start_epoch,
        resume_best_acc=resume_best_acc,
        resume_last_best_epoch=resume_last_best_epoch,
        resume_state=resume_state,
    )
    resume_state = None  # free the CPU copy of the weights before testing

    best_ckpt = find_best_checkpoint(run_dir)
    finalize_run_meta(
        run_dir,
        status="finished",
        best_checkpoint=str(best_ckpt) if best_ckpt else None,
        save_name=config_mod.saveName,
    )
    print("Run finished. run_dir=%s" % run_dir)
    if best_ckpt:
        print("Best checkpoint: %s" % best_ckpt)
    else:
        print("No best checkpoint found under %s" % run_dir)

    if args.no_test:
        print("Skipping post-train test (--no-test).")
        print("Test with: python scripts/test.py --run %s" % run_dir)
        return 0

    if best_ckpt is None:
        print("Skipping post-train test: no best checkpoint to evaluate.")
        return 0

    return run_post_train_test(run_dir)


if __name__ == "__main__":
    main()
