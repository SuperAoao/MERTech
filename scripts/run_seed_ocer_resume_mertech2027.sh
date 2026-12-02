#!/usr/bin/env bash
# Resume MERTech seed 2027 from best_e_200 with patience 800.
# Does not touch GuzPyramidNet runs. Re-eval OCER on val, then summarize.
set -euo pipefail

ROOT=/home/azha0131/CodeRepo/MERTech
LOG="$ROOT/runs/guzheng/_seed_ocer_pipeline.log"
RUN="$ROOT/runs/guzheng/2026-10-25_baseline_seed2027"
CKPT="$RUN/best_e_200"
CFG="$ROOT/configs/seed_ocer/baseline_seed2027.yaml"

mkdir -p "$ROOT/runs/guzheng"
exec > >(tee -a "$LOG") 2>&1

source /home/azha0131/miniconda3/etc/profile.d/conda.sh
conda activate guzheng
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

echo "===== MERTech 2027 RESUME $(date -Iseconds) ====="
echo "checkpoint=$CKPT"
echo "early_stopping=800  validation_interval=20  --resume from best_e_200"
echo "Do not use patience-200 event MA 58.3 in mean±std."

if [[ ! -f "$CKPT" ]]; then
  echo "ERROR: missing $CKPT" >&2
  exit 1
fi

python -u scripts/train.py \
  --config "$CFG" \
  --run-dir "$RUN" \
  --checkpoint "$CKPT" \
  --resume \
  --no-test

echo "===== EVAL MERTech seed=2027 calib=validation ====="
python -u scripts/eval_ocer_decoders.py \
  --run "$RUN" \
  --calib-split validation \
  --model-name MERTech \
  --seed 2027

echo "===== SUMMARIZE $(date -Iseconds) ====="
python -u scripts/summarize_seed_ocer.py

echo "===== PIPELINE_COMPLETE_EMAIL $(date -Iseconds) ====="
echo "md: $ROOT/docs/aaai/seed_ocer_multiseed.md"
echo "email body: $ROOT/runs/guzheng/_seed_ocer_email.txt"
