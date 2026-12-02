#!/usr/bin/env python3
"""Train / evaluate IPT models on CBFdataset with player-based 5-fold CV and inner validation."""
from __future__ import annotations

import argparse
import datetime
import json
import random
import shutil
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

from config_cbf import CBF_TECHNIQUES, DATASET_ROOT, MERT_SAMPLE_RATE, device  # noqa: E402
from fit_cbf import TrainerCBF  # noqa: E402
from lib import Data2Torch2  # noqa: E402
from load_data_cbf import load_cbf_players  # noqa: E402
from model_cbf import SSLNetCBF_IPT  # noqa: E402
from splits_cbf import load_player_folds  # noqa: E402

METRIC_KEYS = ["frame_micro_f1", "frame_macro_f1", "event_micro_f1", "event_macro_f1"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_weight(Ytr: np.ndarray) -> torch.Tensor:
    """Same class weighting as the Guzheng baseline (scripts/train.py); Ytr: [N, C, T]."""
    mp = Ytr.sum(axis=(0, 2)).astype(np.float32)
    mp = np.maximum(mp, 1.0)
    mmp = mp / mp.sum()
    cc = ((mmp.mean() / mmp) * ((1 - mmp) / (1 - mmp.mean()))) ** 0.3
    return torch.from_numpy(cc).float().to(device)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT / "configs" / "cbf" / "ipt_finetune.yaml"))
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--run-dir", default=None, help="Reuse/extend an existing run directory")
    p.add_argument("--max-epochs", type=int, default=None, help="Override training.max_epochs")
    p.add_argument("--validation-interval", type=int, default=None)
    return p.parse_args()


def build_run_dir(cfg: dict) -> Path:
    date = datetime.date.today().isoformat()
    base = ROOT / "runs" / "cbf" / f"{date}_{cfg['experiment_id']}"
    run_dir, k = base, 2
    while run_dir.exists():
        run_dir = base.with_name(f"{base.name}_{k:02d}")
        k += 1
    return run_dir


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


class PlayerCache:
    def __init__(self, processor):
        self.processor = processor
        self._cache = {}

    def get(self, player: str):
        if player not in self._cache:
            X, Y, Y_p, Y_o = load_cbf_players([player], root=str(ROOT / DATASET_ROOT))
            Xs = self.processor(list(X), sampling_rate=MERT_SAMPLE_RATE, return_tensors="pt")["input_values"]
            self._cache[player] = (Xs, Y, Y_p, Y_o)
            print(f"loaded {player}: {Xs.shape[0]} chunks", flush=True)
        return self._cache[player]

    def stack(self, players):
        parts = [self.get(p) for p in players]
        return [
            torch.cat([pt[0] for pt in parts], dim=0),
            np.concatenate([pt[1] for pt in parts], axis=0),
            np.concatenate([pt[2] for pt in parts], axis=0),
            np.concatenate([pt[3] for pt in parts], axis=0),
        ]


def build_model(cfg: dict):
    m = cfg["model"]
    if m["type"] == "ipt_finetune":
        fpt = None
    elif m["type"] == "fpt_ipt_finetune":
        fpt = m["fpt"]
    else:
        raise ValueError(f"unsupported model.type: {m['type']}")
    model = SSLNetCBF_IPT(
        url=m["url"], weight_sum=True, freeze_all=bool(m.get("freeze_all", False)), fpt=fpt
    ).to(device)
    if fpt:
        n = sum(p.numel() for p in model.fpt.parameters())
        print(f"FPT: {fpt} params={n/1e6:.2f}M", flush=True)
    return model


def run_fold(cfg: dict, fold, cache: PlayerCache, run_dir: Path) -> dict:
    tr_cfg, ev_cfg = cfg["training"], cfg["eval"]
    fold_dir = run_dir / f"fold{fold.fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = fold_dir / "val_metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    print(f"\n=== Fold {fold.fold} ===", flush=True)
    print("train:", fold.train_players, "\nval  :", fold.val_players, "\ntest :", fold.test_players, flush=True)
    set_seed(int(cfg["seed"]))

    tr = cache.stack(fold.train_players)
    va = cache.stack(fold.val_players)
    te = cache.stack(fold.test_players)

    bs = int(tr_cfg["batch_size"])
    tr_loader = torch.utils.data.DataLoader(
        Data2Torch2(tr), shuffle=True, batch_size=bs, num_workers=2, pin_memory=True, drop_last=True
    )
    va_loader = torch.utils.data.DataLoader(Data2Torch2(va), batch_size=1, num_workers=2, pin_memory=True)
    te_loader = torch.utils.data.DataLoader(Data2Torch2(te), batch_size=1, num_workers=2, pin_memory=True)

    class_weights = get_weight(tr[1])
    print("class_weights:", [round(float(w), 4) for w in class_weights], flush=True)

    model = build_model(cfg)
    trainer = TrainerCBF(
        model,
        epochs=int(tr_cfg["max_epochs"]),
        lr=float(tr_cfg["lr"]),
        use_onset_loss=bool(tr_cfg.get("use_onset_loss", False)),
        scheduler=tr_cfg.get("scheduler", "legacy_per_epoch"),
        val_interval=int(tr_cfg["validation_interval"]),
        early_stopping=tr_cfg.get("early_stopping"),
        save_dir=str(fold_dir),
        metrics_path=str(metrics_path),
        frame_th=float(ev_cfg["frame_threshold"]),
        onset_tolerance=float(ev_cfg["onset_tolerance"]),
    )
    result = trainer.fit(tr_loader, va_loader, class_weights)

    model.load_state_dict(torch.load(result.best_checkpoint, map_location=device))
    val_best = trainer.evaluate(va_loader)
    test = trainer.evaluate(te_loader)

    rec = {
        "fold": fold.fold,
        "train_players": fold.train_players,
        "val_players": fold.val_players,
        "test_players": fold.test_players,
        "n_chunks": {"train": int(tr[0].shape[0]), "val": int(va[0].shape[0]), "test": int(te[0].shape[0])},
        "best_epoch": result.best_epoch,
        "last_epoch": result.last_epoch,
        "checkpoint": str(Path(result.best_checkpoint).relative_to(run_dir)),
        "val": val_best,
        "test": test,
    }
    with open(fold_dir / "test_metrics.json", "w") as f:
        json.dump(rec, f, indent=2)
    print(
        f"fold={fold.fold} best_epoch={result.best_epoch} TEST "
        + " ".join(f"{k}={test[k]:.4f}" for k in METRIC_KEYS),
        flush=True,
    )
    del model, trainer
    torch.cuda.empty_cache()
    return rec


def write_summary(run_dir: Path, cfg: dict) -> None:
    recs = []
    for p in sorted(run_dir.glob("fold*/test_metrics.json")):
        with open(p) as f:
            recs.append(json.load(f))
    if not recs:
        return
    recs.sort(key=lambda r: r["fold"])
    agg = {}
    for k in METRIC_KEYS + ["legacy_run_event_micro_f1", "legacy_run_event_macro_f1"]:
        vals = np.array([r["test"][k] for r in recs], dtype=np.float64)
        agg[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    per_class = {}
    for kind in ["frame_per_class_f1", "event_per_class_f1"]:
        arr = np.array([r["test"][kind] for r in recs], dtype=np.float64)
        per_class[kind] = {name: float(v) for name, v in zip(CBF_TECHNIQUES, arr.mean(axis=0))}

    summary = {
        "experiment_id": cfg["experiment_id"],
        "folds_done": [r["fold"] for r in recs],
        "mean_std": agg,
        "per_class_mean": per_class,
        "per_fold": [{"fold": r["fold"], "best_epoch": r["best_epoch"], **{k: r["test"][k] for k in METRIC_KEYS}} for r in recs],
        "paper_ipt_finetune": {"frame_micro_f1": 0.928, "frame_macro_f1": 0.835, "event_micro_f1": 0.615, "event_macro_f1": 0.603},
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    lines = [
        f"# {cfg['experiment_id']} — CBFdataset test (folds {summary['folds_done']})",
        "",
        "| | Frame MI | Frame MA | Event MI | Event MA |",
        "|---|---|---|---|---|",
        "| MERTech paper IPT_finetune | 92.8 | 83.5 | 61.5 | 60.3 |",
        "| Ours (mean ± std) | "
        + " | ".join(f"{100*agg[k]['mean']:.1f} ± {100*agg[k]['std']:.1f}" for k in METRIC_KEYS)
        + " |",
        "",
        "| Fold | Best epoch | Frame MI | Frame MA | Event MI | Event MA |",
        "|---|---|---|---|---|---|",
    ]
    for r in summary["per_fold"]:
        lines.append(
            f"| {r['fold']} | {r['best_epoch']} | " + " | ".join(f"{100*r[k]:.1f}" for k in METRIC_KEYS) + " |"
        )
    lines += [
        "",
        "Per-class test F1 (mean over folds):",
        "",
        "| Technique | Frame | Event |",
        "|---|---|---|",
    ]
    for name in CBF_TECHNIQUES:
        lines.append(
            f"| {name} | {100*per_class['frame_per_class_f1'][name]:.1f} | {100*per_class['event_per_class_f1'][name]:.1f} |"
        )
    lines += [
        "",
        "Event metrics follow MERTech's IPT-only protocol: reference events from GT onsets + frames, "
        "estimated events from rising edges of predicted frames, 50 ms onset tolerance. "
        f"Legacy run-based event MI/MA: {100*agg['legacy_run_event_micro_f1']['mean']:.1f} / "
        f"{100*agg['legacy_run_event_macro_f1']['mean']:.1f}.",
    ]
    (run_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if args.max_epochs is not None:
        cfg["training"]["max_epochs"] = args.max_epochs
    if args.validation_interval is not None:
        cfg["training"]["validation_interval"] = args.validation_interval

    run_dir = Path(args.run_dir).resolve() if args.run_dir else build_run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, run_dir / "config.source.yaml")
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({
        "experiment_id": cfg["experiment_id"],
        "source_config": str(config_path.relative_to(ROOT)),
        "git_commit": git_commit(),
        "argv": sys.argv,
        "started": meta.get("started", datetime.datetime.now().isoformat(timespec="seconds")),
        "checkpoint_selection": "inner-validation IPT frame micro-F1 (test never used for selection)",
    })
    meta_path.write_text(json.dumps(meta, indent=2))
    print("run_dir:", run_dir, flush=True)

    _, folds = load_player_folds(str(ROOT / cfg["split_file"]))
    folds = [fd for fd in folds if fd.fold in set(args.folds)]
    if any(not fd.val_players for fd in folds):
        raise RuntimeError("split file has no val_players; inner validation is required")

    processor = Wav2Vec2FeatureExtractor.from_pretrained(cfg["model"]["url"], trust_remote_code=True)
    cache = PlayerCache(processor)
    for fd in folds:
        run_fold(cfg, fd, cache, run_dir)
        write_summary(run_dir, cfg)

    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
