#!/usr/bin/env bash
# Sequential training queue on one GPU: one protocol, a list of model:seed jobs.
# Each job trains (train -> val checkpoint selection -> automatic test eval via
# scripts/train.py). Finished jobs are skipped, interrupted ones resumed.
#
#   PROTOCOL=paper_repro_lrfix QUEUE="mertech_baseline_note:42 fpt_L2N1H8:42" \
#     tmux new-session -d -s lrfix "bash scripts/run_queue.sh"
#
# One line per finished job is appended to runs/<RUNS_SUBDIR>/<protocol>/_events.log
# (DONE / FAILED / SKIP), which monitors can tail.
# RUNS_SUBDIR: guzheng (default) | huqin | eg_solo — must match the protocol's dataset.
# WAIT_FOR: optional tmux session name; the queue starts only after that session ends.
set -uo pipefail

ROOT=/home/azha0131/CodeRepo/MERTech
PROTOCOL=${PROTOCOL:?set PROTOCOL}
QUEUE=${QUEUE:?set QUEUE as "model:seed model:seed ..."}
RUNS_SUBDIR=${RUNS_SUBDIR:-guzheng}
CAMPAIGN_DIR="$ROOT/runs/$RUNS_SUBDIR/$PROTOCOL"
LOG="$CAMPAIGN_DIR/_launch.log"
EVENTS="$CAMPAIGN_DIR/_events.log"
mkdir -p "$CAMPAIGN_DIR"
exec > >(tee -a "$LOG") 2>&1

source /home/azha0131/miniconda3/etc/profile.d/conda.sh
conda activate guzheng
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# Refresh experiments/dashboard.html (gitignored) after every queue event; never fails the queue.
dash() { python3 "$ROOT/scripts/make_dashboard.py" >/dev/null 2>&1 || true; }

if [[ -n "${WAIT_FOR:-}" ]]; then
  echo "$(date -Iseconds) WAIT for tmux session $WAIT_FOR" >> "$EVENTS"
  while tmux has-session -t "=$WAIT_FOR" 2>/dev/null; do sleep 120; done
  echo "$(date -Iseconds) WAIT_DONE $WAIT_FOR" >> "$EVENTS"
fi

echo "===== $PROTOCOL queue: $QUEUE  start $(date -Iseconds)  commit $(git rev-parse --short HEAD) ====="

for job in $QUEUE; do
  model=${job%%:*}; seed=${job##*:}
  run_dir="$CAMPAIGN_DIR/${model}_s${seed}"
  status=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('status',''))" \
           "$run_dir/run_meta.json" 2>/dev/null || true)
  if [[ "$status" == "finished" ]]; then
    echo "[$model s$seed] already finished, skip"
    continue
  fi
  args=(--protocol "$PROTOCOL" --model "$model" --seed "$seed")
  if [[ -d "$run_dir" ]]; then
    if [[ -f "$run_dir/last.pt" ]] || compgen -G "$run_dir/best_e_*" > /dev/null; then
      echo "[$model s$seed] resuming $run_dir (status=$status)"
      args+=(--resume)
    else
      echo "[$model s$seed] $run_dir exists without a checkpoint (status=$status); skipping"
      echo "$(date -Iseconds) SKIP ${model}_s${seed} (dir without checkpoint)" >> "$EVENTS"
      continue
    fi
  fi
  echo "===== [$model s$seed] train start $(date -Iseconds) ====="
  (sleep 300; dash) &
  python -u scripts/train.py "${args[@]}"
  rc=$?
  echo "===== [$model s$seed] exit code $rc at $(date -Iseconds) ====="
  if [[ $rc -eq 0 ]]; then
    echo "$(date -Iseconds) DONE ${model}_s${seed}" >> "$EVENTS"
  else
    echo "$(date -Iseconds) FAILED ${model}_s${seed} rc=$rc" >> "$EVENTS"
  fi
  dash
done

echo "===== $PROTOCOL queue done $(date -Iseconds) ====="
echo "$(date -Iseconds) QUEUE_DONE $PROTOCOL" >> "$EVENTS"
dash
