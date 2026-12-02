#!/usr/bin/env bash
# Wait until GuzPyramidNet seed 2027 eval is done and GPU is free,
# then resume MERTech seed 2027 from best_e_200.
set -euo pipefail

ROOT=/home/azha0131/CodeRepo/MERTech
LOG="$ROOT/runs/guzheng/_seed_ocer_pipeline.log"
GUZ_SUM="$ROOT/runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed2027/ocer_decoders/summary.json"
RESUME="$ROOT/scripts/run_seed_ocer_resume_mertech2027.sh"

mkdir -p "$ROOT/runs/guzheng"
exec > >(tee -a "$LOG") 2>&1

gpu_busy() {
  local apps
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^\s*$/d' || true)
  [[ -n "$apps" ]]
}

echo "===== WAIT Guz 2027 then resume MERTech 2027 $(date -Iseconds) ====="

while true; do
  if [[ -f "$GUZ_SUM" ]] && ! gpu_busy; then
    echo "Guz 2027 eval present and GPU idle at $(date -Iseconds)"
    break
  fi
  sleep 120
done

# Let the current pipeline's summarize (CPU) finish and release the session.
sleep 30

if gpu_busy; then
  echo "GPU became busy again; waiting once more."
  while gpu_busy; do
    sleep 60
  done
fi

exec bash "$RESUME"
