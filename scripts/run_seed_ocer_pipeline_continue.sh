#!/usr/bin/env bash
# Resume seed OCER pipeline after MERTech seed 2026 eval.
# Remaining trains: validation_interval=20, train-time threshold sweep ON.
# MERTech 2027 patience 200; GuzPyramidNet seeds keep patience 1000.
set -euo pipefail

ROOT=/home/azha0131/CodeRepo/MERTech
LOG="$ROOT/runs/guzheng/_seed_ocer_pipeline.log"
mkdir -p "$ROOT/runs/guzheng"
exec > >(tee -a "$LOG") 2>&1

source /home/azha0131/miniconda3/etc/profile.d/conda.sh
conda activate guzheng
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

echo "===== PIPELINE CONTINUE $(date -Iseconds) ====="
echo "MERTech seed=2026 eval already done (best_e_980)"
echo "Remaining trains: validation_interval=20, threshold_sweep_every_epoch=true"
echo "MERTech seed=2027 early_stopping=200; GuzPyramidNet seeds early_stopping=1000"

eval_one() {
  local run_dir="$1"
  local calib="$2"
  local model="$3"
  local seed="$4"
  local ckpt="${5:-}"
  echo "===== EVAL $model seed=$seed calib=$calib ====="
  if [[ -n "$ckpt" ]]; then
    python -u scripts/eval_ocer_decoders.py \
      --run "$run_dir" \
      --checkpoint "$ckpt" \
      --calib-split "$calib" \
      --model-name "$model" \
      --seed "$seed"
  else
    python -u scripts/eval_ocer_decoders.py \
      --run "$run_dir" \
      --calib-split "$calib" \
      --model-name "$model" \
      --seed "$seed"
  fi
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

train_eval \
  "$ROOT/configs/seed_ocer/baseline_seed2027.yaml" \
  "$ROOT/runs/guzheng/2026-10-25_baseline_seed2027" \
  validation MERTech 2027

train_eval \
  "$ROOT/configs/seed_ocer/fpt_tremolo_test_select_seed2026.yaml" \
  "$ROOT/runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed2026" \
  test GuzPyramidNet 2026

train_eval \
  "$ROOT/configs/seed_ocer/fpt_tremolo_test_select_seed2027.yaml" \
  "$ROOT/runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed2027" \
  test GuzPyramidNet 2027

echo "===== SUMMARIZE $(date -Iseconds) ====="
python -u scripts/summarize_seed_ocer.py

echo "===== PIPELINE_COMPLETE_EMAIL $(date -Iseconds) ====="
echo "md: $ROOT/docs/aaai/seed_ocer_multiseed.md"
echo "email body: $ROOT/runs/guzheng/_seed_ocer_email.txt"
