#!/usr/bin/env python3
"""
Build experiments/runs_index.csv: one row per run directory under runs/.

For every run it records what the run *actually* used (from resolved_config.yaml
when present, else the raw config.yaml snapshot — keys a legacy config did not
set are shown as "?" because the config.py default may have changed since), its
status, provenance, and best-checkpoint validation metrics.

Manual status/notes (e.g. "invalid: selected on test") live in
experiments/run_annotations.yaml and override/augment the automatic fields:

    guzheng/2026-07-22_fpt_tremolo_test_select:
      status: invalid
      note: checkpoint selected on test split

Usage:
    python scripts/runs_index.py                 # write experiments/runs_index.csv
    python scripts/runs_index.py --print         # also print a table
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "experiments" / "runs_index.csv"
ANNOTATIONS = ROOT / "experiments" / "run_annotations.yaml"
STALE_SECONDS = 2 * 3600  # 'running' with no metrics update for this long -> stale

COLUMNS = [
    "run_id", "dataset", "protocol_id", "model_id", "seed", "status", "note",
    "config_mode", "git_commit", "git_dirty",
    "arch", "lr_schedule", "onset_weight", "pitch_weight", "tsos",
    "train_groups", "eval_split", "ckpt_metric",
    "best_epoch", "last_epoch", "ckpt_score",
    "frame_micro_f1", "frame_macro_f1", "event_micro_f1", "event_macro_f1",
    "started_at",
]


def _load_yaml(p: Path) -> Dict[str, Any]:
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _get(d: Dict[str, Any], dotted: str, default: Any = "?") -> Any:
    cur: Any = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _metrics(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def _pct(x: Optional[float]) -> str:
    return "" if x is None else f"{100 * float(x):.1f}"


def summarize(run_dir: Path, annotations: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    cfg_path = run_dir / "config.yaml"
    meta_path = run_dir / "run_meta.json"
    metrics_path = run_dir / "ipt_metrics.jsonl"
    if not (cfg_path.exists() or meta_path.exists() or metrics_path.exists()):
        return None
    run_id = str(run_dir.relative_to(RUNS))
    resolved = run_dir / "resolved_config.yaml"
    cfg = _load_yaml(resolved if resolved.exists() else cfg_path)
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    model = cfg.get("model", {}) or {}
    if model.get("use_fpt") is True:
        arch = "FPT L%sN%sH%s" % (
            model.get("fpt_levels", "?"), model.get("fpt_num_layers", "?"),
            model.get("fpt_num_heads", "?"),
        )
        if model.get("fpt_style", "fpn") != "fpn":
            arch += " " + str(model["fpt_style"])
        if model.get("fpt_res_gate_mode") == "fixed":
            arch += " gate=fixed"
    elif model.get("use_fpt") is False:
        arch = "baseline"
    else:
        arch = "?"
    if model.get("use_pn_head"):
        arch += " +PN"
    if model.get("use_fpt_onset_bypass"):
        arch += " +onset_bypass"
    if model.get("use_note_head"):
        arch += " +note"

    fixed = _get(cfg, "training.use_fixed_optimizer_scheduler")
    lr_schedule = {True: "fixed", False: "legacy"}.get(fixed, "?")
    tsos = _get(cfg, "eval.tremolo_onset_suppress.enabled")
    if tsos == "?" and isinstance(_get(cfg, "eval.tremolo_onset_suppress", None), bool):
        tsos = cfg["eval"]["tremolo_onset_suppress"]

    rows = _metrics(metrics_path)
    scored = [r for r in rows if r.get("checkpoint_score") is not None]
    best = max(scored, key=lambda r: r["checkpoint_score"]) if scored else None
    ipt = (best or {}).get("ipt_default") or {}

    status = meta.get("status", "unknown" if rows else "empty")
    if status == "running" and metrics_path.exists():
        if time.time() - metrics_path.stat().st_mtime > STALE_SECONDS:
            status = "stale"  # process gone without finalizing (e.g. SIGKILL / old code)

    ann = annotations.get(run_id, {}) or {}
    row = {
        "run_id": run_id,
        "dataset": cfg.get("dataset", run_id.split("/")[0]),
        "protocol_id": cfg.get("protocol_id", ""),
        "model_id": cfg.get("model_id", ""),
        "seed": cfg.get("seed", "?"),
        "status": ann.get("status", status),
        "note": ann.get("note", ""),
        "config_mode": meta.get("config_mode", "legacy"),
        "git_commit": (meta.get("git_commit") or "")[:8],
        "git_dirty": meta.get("git_dirty", "?"),
        "arch": arch,
        "lr_schedule": lr_schedule,
        "onset_weight": _get(cfg, "loss.onset_weight"),
        "pitch_weight": _get(cfg, "loss.pitch_weight"),
        "tsos": tsos,
        "train_groups": ",".join(cfg.get("train_groups", []) or []) or "?",
        "eval_split": cfg.get("eval_split", "?"),
        "ckpt_metric": _get(cfg, "training.best_checkpoint_metric"),
        "best_epoch": (best or {}).get("epoch", ""),
        "last_epoch": rows[-1].get("epoch", "") if rows else "",
        "ckpt_score": "" if not best else f"{best['checkpoint_score']:.4f}",
        "frame_micro_f1": _pct(_get(ipt, "frame.micro_f1", None)),
        "frame_macro_f1": _pct(_get(ipt, "frame.macro_f1", None)),
        "event_micro_f1": _pct(_get(ipt, "event.micro_f1", None)),
        "event_macro_f1": _pct(_get(ipt, "event.macro_f1", None)),
        "started_at": (meta.get("started_at") or "")[:19],
    }
    return row


def find_run_dirs() -> List[Path]:
    found = set()
    for marker in ("run_meta.json", "config.yaml", "ipt_metrics.jsonl"):
        for p in RUNS.rglob(marker):
            if any(part.startswith("_") for part in p.relative_to(RUNS).parts[:-1]):
                continue  # campaign folders like _level_sweep_fair_phase2/
            found.add(p.parent)
    return sorted(found)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--print", action="store_true", dest="do_print")
    args = ap.parse_args()

    annotations = _load_yaml(ANNOTATIONS) if ANNOTATIONS.exists() else {}
    rows = [r for d in find_run_dirs() if (r := summarize(d, annotations))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    unknown = sorted(set(annotations) - {r["run_id"] for r in rows})
    if unknown:
        print("WARNING: annotations for unknown runs: " + ", ".join(unknown), file=sys.stderr)
    print(f"Wrote {len(rows)} runs to {args.out}")
    if args.do_print:
        cols = ["run_id", "status", "arch", "lr_schedule", "onset_weight", "tsos",
                "eval_split", "seed", "best_epoch", "frame_macro_f1", "event_macro_f1"]
        for r in rows:
            print("  ".join(str(r[c]) for c in cols))


if __name__ == "__main__":
    main()
