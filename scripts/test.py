#!/usr/bin/env python3
"""Evaluate a trained Guzheng IPT checkpoint on the test split."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "function"))

from experiment_config import (  # noqa: E402
    REPO_ROOT,
    apply_experiment_config,
    find_best_checkpoint,
    load_experiment_config,
    load_sslnet_state_dict,
    resolve_config_for_run,
    _is_eg_solo_dataset,
    _is_huqin_dataset,
)
from load_data import load  # noqa: E402
from metrics_ipt import (  # noqa: E402
    bundle_to_json_serializable,
    format_ipt_test_report,
    run_full_validation_metrics,
    run_pn_head_comparison_metrics,
)
from model import SSLNet  # noqa: E402
import config as config_mod  # noqa: E402
import metrics_ipt  # noqa: E402


def frame_pp_summary(val_bundle: dict) -> dict:
    """Frame F1 after MERTech post-processing (the MERTech paper's frame protocol).

    Events are extracted from shared onset + IPT frames and rendered back to
    frames (lib.compute_metrics_with_note); read from val_bundle["prepost"],
    which is already computed. Adds a macro F1 (mean of the per-class values).
    Does not change any existing metric.
    """
    pp = val_bundle["prepost"]
    per_class = [float(x) for x in pp["per_class_frame_f1_after"]]
    names = list(metrics_ipt.IPT_NAMES)[: len(per_class)]
    return {
        "protocol": "post-processed (events from onset+frames rendered to frames; MERTech paper)",
        "micro_f1": float(pp["after"]["frame_f1"]),
        "macro_f1": float(sum(per_class) / len(per_class)) if per_class else 0.0,
        "precision": float(pp["after"]["frame_precision"]),
        "recall": float(pp["after"]["frame_recall"]),
        "per_class_f1": dict(zip(names, per_class)),
    }


def format_frame_pp_section(val_bundle: dict, frame_pp: dict) -> str:
    raw = val_bundle["ipt_default_thresholds"]["frame"]
    raw_pc = raw["per_class_f1"]
    if not isinstance(raw_pc, dict):
        raw_pc = dict(zip(metrics_ipt.IPT_NAMES, raw_pc))
    bar = "=" * 72
    lines = [
        "",
        bar,
        "FRAME metrics: raw vs post-processed (PP = MERTech paper frame protocol)",
        bar,
        "FRAME  [raw]  MI-F1: %5.1f%%   MA-F1: %5.1f%%" % (100 * raw["micro_f1"], 100 * raw["macro_f1"]),
        "FRAME  [PP ]  MI-F1: %5.1f%%   MA-F1: %5.1f%%   P/R: %5.1f%% / %5.1f%%" % (
            100 * frame_pp["micro_f1"], 100 * frame_pp["macro_f1"],
            100 * frame_pp["precision"], 100 * frame_pp["recall"]),
        "-" * 72,
        "class          raw frame   PP frame",
    ]
    for name, v in frame_pp["per_class_f1"].items():
        r = raw_pc.get(name)
        lines.append("%-12s %9s %9.1f%%" % (name, ("%.1f%%" % (100 * r)) if r is not None else "-", 100 * v))
    lines.append(bar)
    return "\n".join(lines) + "\n"


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_filename(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name)


def model_name_from_run(run_dir: Path, checkpoint_path: Path) -> str:
    ckpt_base = checkpoint_path.name
    return f"{run_dir.name}_{ckpt_base}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test MERTech Guzheng IPT model")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--run",
        type=str,
        help="Run directory (loads config.yaml snapshot from this run)",
    )
    group.add_argument(
        "--config",
        type=str,
        help="Experiment YAML only (no run snapshot; for legacy checkpoints)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path (default: newest best_e_* under --run)",
    )
    parser.add_argument(
        "--test-group",
        type=str,
        default="test",
        help="Comma-separated label splits to evaluate (default: test)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Where to write reports (default: <run>/test or output/test_results)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed override (default: from config)",
    )
    return parser.parse_args()


def resolve_checkpoint(args: argparse.Namespace, run_dir: Path | None) -> Path:
    if args.checkpoint:
        ckpt = Path(args.checkpoint).resolve()
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        return ckpt
    if run_dir is None:
        raise ValueError("--checkpoint is required when not using --run")
    ckpt = find_best_checkpoint(run_dir)
    if ckpt is None:
        raise FileNotFoundError(f"No best_e_* checkpoint found under: {run_dir}")
    return ckpt.resolve()


def main() -> None:
    args = parse_args()
    run_dir: Path | None = None

    if args.run:
        run_dir = Path(args.run).resolve()
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        cfg = resolve_config_for_run(run_dir)
        apply_experiment_config(cfg, run_dir=str(run_dir))
    else:
        from experiment_config import load_experiment_config

        config_path = Path(args.config).resolve()
        cfg = load_experiment_config(config_path)
        apply_experiment_config(cfg, run_dir=None)

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    set_seed(seed)

    checkpoint_path = resolve_checkpoint(args, run_dir)
    test_groups = [g.strip() for g in args.test_group.split(",") if g.strip()]

    if args.output_dir:
        results_dir = Path(args.output_dir).resolve()
    elif run_dir is not None:
        results_dir = run_dir / "test"
    else:
        results_dir = REPO_ROOT / "output" / "test_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    test_time = datetime.now()
    test_time_str = test_time.strftime("%Y%m%d_%H%M%S")
    model_name = (
        model_name_from_run(run_dir, checkpoint_path)
        if run_dir is not None
        else f"{config_mod.EXPERIMENT_ID}_{checkpoint_path.name}"
    )

    model = SSLNet(
        url=config_mod.URL,
        class_num=config_mod.NUM_LABELS * (config_mod.MAX_MIDI - config_mod.MIN_MIDI + 1),
        weight_sum=1,
        freeze_all=config_mod.FREEZE_ALL,
    ).to(config_mod.device)
    load_sslnet_state_dict(model, checkpoint_path)
    model.eval()
    print("finishing loading model")

    if _is_eg_solo_dataset(config_mod.DATASET):
        from load_data_eg_solo import load_eg_solo_split

        split_path = getattr(config_mod, "SPLIT_FILE", None) or str(
            REPO_ROOT / "data" / "splits" / "eg_solo" / "eg_solo_train_test_13.json"
        )
        if not os.path.isabs(split_path):
            split_path = str(REPO_ROOT / split_path)
        root = config_mod.dataset_dir()
        if not os.path.isabs(root):
            root = str(REPO_ROOT / root)
        # EG_Solo uses one split name; --test-group may be "test" or "validation"
        split_name = test_groups[0] if test_groups else "test"
        print(
            "[dataset] EG_Solo root=%s split=%s group=%s"
            % (root, split_path, split_name)
        )
        Xte, Yte, _, Yte_o = load_eg_solo_split(
            split_name,
            split_path=split_path,
            root=root,
            pad_chunks=False,
        )
    elif _is_huqin_dataset(config_mod.DATASET):
        from load_data_huqin import load_huqin_split

        split_name = test_groups[0] if test_groups else "test"
        print("[dataset] CCOM-HuQin split=%s group=%s" % (config_mod.SPLIT_FILE, split_name))
        Xte, Yte, _, Yte_o = load_huqin_split(split_name, config_mod.SPLIT_FILE, pad_chunks=False)
    else:
        dataset_root = config_mod.dataset_dir()
        wav_dir = os.path.join(dataset_root, "data")
        csv_dir = os.path.join(dataset_root, "labels")
        Xte, Yte, _, Yte_o, _, _ = load(wav_dir, csv_dir, test_groups, None, None)
    print("finishing loading dataset")

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        config_mod.URL, trust_remote_code=True
    )

    pred_ipt_chunks = []
    tar_ipt_chunks = []
    pred_onset_chunks = []
    tar_onset_chunks = []
    pred_pitch_chunks = []
    pred_pn_head_chunks = []
    pred_ipt_pn_chunks = []
    collect_pn_ablation = config_mod.USE_PN_HEAD

    print("start predicting...")
    with torch.no_grad():
        for i, x in enumerate(Xte):
            data = (
                processor(x, sampling_rate=config_mod.MERT_SAMPLE_RATE, return_tensors="pt")[
                    "input_values"
                ]
                .float()
                .to(config_mod.device)
            )
            target = Yte[i]
            target_o = Yte_o[i]
            IPT_pred, pitch_pred, onset_pred = model(data)
            f_pred = torch.sigmoid(IPT_pred.squeeze(0)).detach().cpu().numpy()
            p_pred = torch.sigmoid(pitch_pred.squeeze(0)).detach().cpu().numpy()
            o_pred = torch.sigmoid(onset_pred.squeeze(0)).detach().cpu().numpy()

            t_len = target.shape[-1]
            pred_ipt_chunks.append(f_pred[:, :t_len].copy())
            tar_ipt_chunks.append(np.asarray(target[:, :t_len], dtype=np.float32))
            pred_onset_chunks.append(o_pred[:, :t_len].copy())
            tar_onset_chunks.append(np.asarray(target_o[:, :t_len], dtype=np.float32))
            pred_pitch_chunks.append(p_pred[:, :t_len].copy())
            if collect_pn_ablation and model._pn_aux_logit is not None:
                fused = f_pred[:, :t_len].copy()
                pn_head_prob = (
                    torch.sigmoid(model._pn_aux_logit.squeeze(0)[:t_len])
                    .detach()
                    .cpu()
                    .numpy()
                )
                ipt_pn_prob = (
                    torch.sigmoid(model._pn_ipt_logit.squeeze(0)[:t_len])
                    .detach()
                    .cpu()
                    .numpy()
                )
                pn_idx = config_mod.PN_IDX
                head_only = fused.copy()
                head_only[pn_idx, :] = pn_head_prob
                ipt_only = fused.copy()
                ipt_only[pn_idx, :] = ipt_pn_prob
                pred_pn_head_chunks.append(head_only)
                pred_ipt_pn_chunks.append(ipt_only)

    val_bundle = run_full_validation_metrics(
        pred_ipt_chunks,
        tar_ipt_chunks,
        pred_onset_chunks,
        tar_onset_chunks,
        do_threshold_sweep=True,
        onset_tolerance=config_mod.EVAL_ONSET_TOLERANCE,
        event_gap_seconds=config_mod.EVAL_EVENT_GAP_SECONDS,
        default_onset_th=config_mod.EVAL_ONSET_THRESHOLD,
        default_frame_th=config_mod.EVAL_FRAME_THRESHOLD,
        sweep_focus_classes=config_mod.THRESHOLD_SWEEP_FOCUS_CLASSES,
        pred_pitch_chunks=pred_pitch_chunks,
        tremolo_onset_suppress=config_mod.EVAL_TREMOLO_ONSET_SUPPRESS,
        tremolo_onset_suppress_pitch_th=config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_PITCH_THRESHOLD,
        tremolo_onset_suppress_align_lookback=config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_ALIGN_LOOKBACK,
    )

    if collect_pn_ablation and pred_pn_head_chunks:
        sweep = val_bundle.get("threshold_sweep")
        val_bundle["pn_comparison"] = run_pn_head_comparison_metrics(
            pred_ipt_chunks,
            pred_pn_head_chunks,
            pred_ipt_pn_chunks,
            tar_ipt_chunks,
            pred_onset_chunks,
            tar_onset_chunks,
            fusion_alpha=config_mod.PN_FUSION_ALPHA,
            onset_tolerance=config_mod.EVAL_ONSET_TOLERANCE,
            event_gap_seconds=config_mod.EVAL_EVENT_GAP_SECONDS,
            default_onset_th=config_mod.EVAL_ONSET_THRESHOLD,
            default_frame_th=config_mod.EVAL_FRAME_THRESHOLD,
            onset_th_per_class=sweep["onset_th_per_class"] if sweep else None,
            frame_th_per_class=sweep["frame_th_per_class"] if sweep else None,
            pred_pitch_chunks=pred_pitch_chunks,
            tremolo_onset_suppress=config_mod.EVAL_TREMOLO_ONSET_SUPPRESS,
            tremolo_onset_suppress_pitch_th=config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_PITCH_THRESHOLD,
            tremolo_onset_suppress_align_lookback=config_mod.EVAL_TREMOLO_ONSET_SUPPRESS_ALIGN_LOOKBACK,
        )

    report = format_ipt_test_report(
        val_bundle,
        model_name=model_name,
        checkpoint_path=str(checkpoint_path),
        test_time=test_time.strftime("%Y-%m-%d %H:%M:%S"),
        dataset=config_mod.DATASET,
        test_group=",".join(test_groups),
    )
    frame_pp = frame_pp_summary(val_bundle)
    report += format_frame_pp_section(val_bundle, frame_pp)

    out_txt = results_dir / safe_filename(f"{model_name}_{test_time_str}.txt")
    out_json = results_dir / safe_filename(f"{model_name}_{test_time_str}.json")

    result_payload = {
        "experiment_id": config_mod.EXPERIMENT_ID,
        "model_name": model_name,
        "save_name": config_mod.saveName,
        "run_dir": str(run_dir) if run_dir else None,
        "checkpoint": str(checkpoint_path),
        "test_time": test_time.isoformat(),
        "dataset": config_mod.DATASET,
        "test_group": test_groups,
        "metrics": bundle_to_json_serializable(val_bundle),
    }
    result_payload["metrics"]["frame_pp"] = frame_pp

    with out_txt.open("w", encoding="utf-8") as f:
        f.write(report)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    if run_dir is not None:
        latest_path = run_dir / "test" / "latest.json"
        with latest_path.open("w", encoding="utf-8") as f:
            json.dump(result_payload, f, indent=2)

    print(report)
    print("Saved report: %s" % out_txt)
    print("Saved JSON  : %s" % out_json)


if __name__ == "__main__":
    main()
