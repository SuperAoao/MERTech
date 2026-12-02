#!/usr/bin/env bash
# Sequential extra-seed pipeline:
#   1–2  fixed residual gate (gate1) seeds 2026 / 2027  (score-chase)
#   3–4  flat L1/N3/H8 seeds 2026 / 2027                 (fair)
# Reuses existing seed-42 runs. Intended for tmux session gate_flat_seeds.
set -euo pipefail

ROOT=/home/azha0131/CodeRepo/MERTech
LOG="$ROOT/runs/guzheng/_gate_flat_multiseed.log"
mkdir -p "$ROOT/runs/guzheng"
exec > >(tee -a "$LOG") 2>&1

source /home/azha0131/miniconda3/etc/profile.d/conda.sh
conda activate guzheng
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

echo "===== GATE_FLAT PIPELINE START $(date -Iseconds) ====="

eval_one() {
  local run_dir="$1"
  local calib="$2"
  local model="$3"
  local seed="$4"
  echo "===== EVAL $model seed=$seed calib=$calib ====="
  python -u scripts/eval_ocer_decoders.py \
    --run "$run_dir" \
    --calib-split "$calib" \
    --model-name "$model" \
    --seed "$seed"
}

train_eval() {
  local cfg="$1"
  local run_dir="$2"
  local calib="$3"
  local model="$4"
  local seed="$5"
  echo "===== TRAIN $model seed=$seed cfg=$cfg ====="
  python -u scripts/train.py --config "$cfg" --run-dir "$run_dir" --no-test
  eval_one "$run_dir" "$calib" "$model" "$seed"
}

# Existing seed-42 checkpoints: OCER only, no retrain.
eval_one \
  "$ROOT/runs/guzheng/2026-07-25_fpt_tremolo_test_select_gate1" \
  test Gate1 42
eval_one \
  "$ROOT/runs/guzheng/2026-10-19_fpt_flat_L1_N3_H8" \
  validation FlatL1N3 42

train_eval \
  "$ROOT/configs/multiseed/gate1_seed2026.yaml" \
  "$ROOT/runs/guzheng/2026-10-29_gate1_seed2026" \
  test Gate1 2026

train_eval \
  "$ROOT/configs/multiseed/gate1_seed2027.yaml" \
  "$ROOT/runs/guzheng/2026-10-29_gate1_seed2027" \
  test Gate1 2027

train_eval \
  "$ROOT/configs/multiseed/flat_L1_N3_H8_seed2026.yaml" \
  "$ROOT/runs/guzheng/2026-10-29_flat_L1_N3_H8_seed2026" \
  validation FlatL1N3 2026

train_eval \
  "$ROOT/configs/multiseed/flat_L1_N3_H8_seed2027.yaml" \
  "$ROOT/runs/guzheng/2026-10-29_flat_L1_N3_H8_seed2027" \
  validation FlatL1N3 2027

echo "===== SUMMARIZE $(date -Iseconds) ====="
python -u scripts/summarize_gate_flat_multiseed.py

echo "===== GATE_FLAT_PIPELINE_COMPLETE $(date -Iseconds) ====="
echo "md: $ROOT/docs/aaai/gate1_flat_multiseed.md"
echo "email body: $ROOT/runs/guzheng/_gate_flat_email.txt"
