#!/usr/bin/env bash
# MERTech paper reproduction: protocol paper_repro x model mertech_baseline,
# one run per seed, sequentially on one GPU. Each run trains on train, selects
# the checkpoint on validation, then evaluates the best checkpoint on test
# (scripts/test.py, automatic post-train step).
#
#   tmux new-session -d -s paper_repro \
#     "bash /home/azha0131/CodeRepo/MERTech/scripts/run_paper_repro.sh"
#   SEEDS="42" bash scripts/run_paper_repro.sh     # subset of seeds
#
# Re-running is safe: finished seeds are skipped, interrupted seeds with a
# best checkpoint are resumed.
set -uo pipefail

ROOT=/home/azha0131/CodeRepo/MERTech
PROTOCOL=paper_repro
MODEL=mertech_baseline
SEEDS=${SEEDS:-"42 2026 2027"}
CAMPAIGN_DIR="$ROOT/runs/guzheng/$PROTOCOL"
LOG="$CAMPAIGN_DIR/_launch.log"
mkdir -p "$CAMPAIGN_DIR"
exec > >(tee -a "$LOG") 2>&1

source /home/azha0131/miniconda3/etc/profile.d/conda.sh
conda activate guzheng
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

echo "===== $PROTOCOL / $MODEL  seeds: $SEEDS  start $(date -Iseconds)  commit $(git rev-parse --short HEAD) ====="

for seed in $SEEDS; do
  run_dir="$CAMPAIGN_DIR/${MODEL}_s${seed}"
  status=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('status',''))" \
           "$run_dir/run_meta.json" 2>/dev/null || true)
  if [[ "$status" == "finished" ]]; then
    echo "[seed $seed] already finished, skip"
    continue
  fi
  args=(--protocol "$PROTOCOL" --model "$MODEL" --seed "$seed")
  if [[ -d "$run_dir" ]]; then
    if [[ -f "$run_dir/last.pt" ]] || compgen -G "$run_dir/best_e_*" > /dev/null; then
      echo "[seed $seed] resuming $run_dir (status=$status)"
      args+=(--resume)
    else
      echo "[seed $seed] $run_dir exists without a checkpoint (status=$status); inspect/remove it, skipping"
      continue
    fi
  fi
  echo "===== [seed $seed] train start $(date -Iseconds) ====="
  python -u scripts/train.py "${args[@]}"
  echo "===== [seed $seed] exit code $? at $(date -Iseconds) ====="
done

echo "===== $PROTOCOL done $(date -Iseconds) ====="
