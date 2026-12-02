#!/usr/bin/env bash
# Sequential fair-protocol L1/L2 pyramid, no PN head (clone of L4_N1_H4 nopn).
# Waits for gate_flat_seeds / leftover train.py so GPU 0 is free.
# Intended for tmux session l1_l2_nopn.
set -euo pipefail

ROOT=/home/azha0131/CodeRepo/MERTech
LOG="$ROOT/runs/guzheng/_fpt_hparam_L1_L2_nopn.log"
mkdir -p "$ROOT/runs/guzheng"
exec > >(tee -a "$LOG") 2>&1

source /home/azha0131/miniconda3/etc/profile.d/conda.sh
conda activate guzheng
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

echo "===== L1_L2_NOPN PIPELINE START $(date -Iseconds) ====="

echo "===== WAIT GPU (gate_flat_seeds / train.py) $(date -Iseconds) ====="
while tmux has-session -t gate_flat_seeds 2>/dev/null \
  || pgrep -f "scripts/train.py" >/dev/null \
  || pgrep -f "scripts/eval_ocer_decoders.py" >/dev/null; do
  echo "still busy $(date -Iseconds)"
  sleep 120
done
echo "===== GPU FREE $(date -Iseconds) ====="

eval_one() {
  local run_dir="$1"
  local model="$2"
  echo "===== EVAL $model seed=42 calib=validation ====="
  python -u scripts/eval_ocer_decoders.py \
    --run "$run_dir" \
    --calib-split validation \
    --model-name "$model" \
    --seed 42
}

train_eval() {
  local cfg="$1"
  local run_dir="$2"
  local model="$3"
  echo "===== TRAIN $model cfg=$cfg ====="
  python -u scripts/train.py --config "$cfg" --run-dir "$run_dir" --no-test
  eval_one "$run_dir" "$model"
}

train_eval \
  "$ROOT/configs/fpt_hparam_search/fpt_hparam_L1_N1_H4.yaml" \
  "$ROOT/runs/guzheng/2026-11-01_fpt_hparam_L1_N1_H4" \
  L1N1H4

train_eval \
  "$ROOT/configs/fpt_hparam_search/fpt_hparam_L2_N1_H4_nopn.yaml" \
  "$ROOT/runs/guzheng/2026-11-01_fpt_hparam_L2_N1_H4_nopn" \
  L2N1H4nopn

echo "===== L1_L2_NOPN_PIPELINE_COMPLETE $(date -Iseconds) ====="
echo "log: $LOG"
