#!/usr/bin/env bash
# Phase-1 fair / no-PN level sweep: L∈{1..6} at N=1 H=8 (seed 42).
# Reuses baseline, flat L1/N3, and finished L4_N1_H8.
# Resume-safe: skips cells with status finished|reuse (train) and existing OCER.
#
#   tmux new-session -d -s level_sweep_fair \
#     "bash /home/azha0131/CodeRepo/MERTech/scripts/run_level_sweep_fair.sh"
set -euo pipefail

ROOT=/home/azha0131/CodeRepo/MERTech
MANIFEST="$ROOT/runs/guzheng/_level_sweep_fair/manifest.json"
LOG="$ROOT/runs/guzheng/_level_sweep_fair.log"
STATE_DIR="$ROOT/runs/guzheng/_level_sweep_fair"
mkdir -p "$STATE_DIR"
exec > >(tee -a "$LOG") 2>&1

source /home/azha0131/miniconda3/etc/profile.d/conda.sh
conda activate guzheng
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

echo "===== LEVEL_SWEEP_FAIR START $(date -Iseconds) ====="
echo "manifest: $MANIFEST"
echo "log: $LOG"

wait_gpu() {
  echo "===== WAIT GPU (other train/ocer) $(date -Iseconds) ====="
  while pgrep -f "scripts/train.py" >/dev/null \
    || pgrep -f "scripts/eval_ocer_decoders.py" >/dev/null; do
    # Allow ourselves: if only this pipeline's child is running, break.
    # Conservative: sleep while *any* train/ocer exists outside our wait.
    # Parent script is not train.py, so a foreign train blocks us.
    echo "still busy $(date -Iseconds)"
    sleep 120
  done
  echo "===== GPU FREE $(date -Iseconds) ====="
}

set_status() {
  local id="$1"
  local status="$2"
  python3 - "$MANIFEST" "$id" "$status" <<'PY'
import json, sys
from pathlib import Path
path, cid, status = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
data = json.loads(path.read_text())
for c in data["cells"]:
    if c["id"] == cid:
        c["status"] = status
        break
else:
    raise SystemExit(f"cell not found: {cid}")
path.write_text(json.dumps(data, indent=2) + "\n")
print(f"manifest {cid} -> {status}")
PY
}

has_finished_train() {
  local run_dir="$1"
  local meta="$ROOT/$run_dir/run_meta.json"
  [[ -f "$meta" ]] || return 1
  python3 - "$meta" <<'PY'
import json, sys
m = json.loads(open(sys.argv[1]).read())
raise SystemExit(0 if m.get("status") == "finished" else 1)
PY
}

has_ocer() {
  local run_dir="$1"
  [[ -f "$ROOT/$run_dir/ocer_decoders/summary.json" ]]
}

eval_ocer() {
  local run_dir="$1"
  local model="$2"
  if has_ocer "$run_dir"; then
    echo "===== SKIP OCER (exists) $model ====="
    return 0
  fi
  echo "===== OCER $model ====="
  python -u scripts/eval_ocer_decoders.py \
    --run "$ROOT/$run_dir" \
    --calib-split validation \
    --model-name "$model" \
    --seed 42
}

train_one() {
  local id="$1"
  local cfg="$2"
  local run_dir="$3"
  local model="$4"

  if has_finished_train "$run_dir"; then
    echo "===== SKIP TRAIN (finished) $id ====="
    set_status "$id" "finished"
  else
    wait_gpu
    set_status "$id" "running"
    echo "===== TRAIN $id cfg=$cfg ====="
    mkdir -p "$ROOT/$run_dir"
    if python -u scripts/train.py \
      --config "$ROOT/$cfg" \
      --run-dir "$ROOT/$run_dir" \
      --no-test; then
      set_status "$id" "finished"
      echo "===== TRAIN DONE $id $(date -Iseconds) ====="
    else
      set_status "$id" "failed"
      echo "===== TRAIN FAILED $id $(date -Iseconds) ====="
      return 1
    fi
  fi

  eval_ocer "$run_dir" "$model"
}

# Phase-1 order: L1 → L2 → L3 → (L4 reuse) → L5 → L6
# Also OCER baseline/flat/L4 if missing.

echo "===== REUSE OCER PASS ====="
eval_ocer "runs/guzheng/2026-05-21_baseline" "MERTech" || true
eval_ocer "runs/guzheng/2026-10-19_fpt_flat_L1_N3_H8" "FlatL1N3" || true
eval_ocer "runs/guzheng/2026-10-23_fpt_hparam_L4_N1_H8" "L4N1H8" || true
set_status "L4_N1_H8" "reuse"

train_one L1_N1_H8 \
  configs/fpt_level_sweep_fair/L1_N1_H8_nopn.yaml \
  runs/guzheng/2026-11-09_fpt_level_L1_N1_H8_nopn \
  L1N1H8

train_one L2_N1_H8 \
  configs/fpt_level_sweep_fair/L2_N1_H8_nopn.yaml \
  runs/guzheng/2026-11-09_fpt_level_L2_N1_H8_nopn \
  L2N1H8

train_one L3_N1_H8 \
  configs/fpt_level_sweep_fair/L3_N1_H8_nopn.yaml \
  runs/guzheng/2026-11-09_fpt_level_L3_N1_H8_nopn \
  L3N1H8

# L4 already reused above

train_one L5_N1_H8 \
  configs/fpt_level_sweep_fair/L5_N1_H8_nopn.yaml \
  runs/guzheng/2026-11-09_fpt_level_L5_N1_H8_nopn \
  L5N1H8

train_one L6_N1_H8 \
  configs/fpt_level_sweep_fair/L6_N1_H8_nopn.yaml \
  runs/guzheng/2026-11-09_fpt_level_L6_N1_H8_nopn \
  L6N1H8

echo "===== LEVEL_SWEEP_FAIR_PHASE1_COMPLETE $(date -Iseconds) ====="
echo "Next: pick L* from Prior event MA (TSOS off), then Phase-2 N×H."
touch "$STATE_DIR/PHASE1_DONE"
