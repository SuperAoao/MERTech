#!/usr/bin/env bash
# MuQ-LC reproduction pipeline (seed 42): B0 -> B1 -> onset head + decoder -> evaluation.
# Waits for tmux session $WAIT_FOR (exact name) to end before using the GPU.
# Each stage is skipped if its status.json says finished; an interrupted stage resumes (activity) or restarts.
#   tmux new -d -s muqlc_repro 'bash muqlc/run_all.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/muqlc/bin/python}
SEED=${SEED:-42}
ROOT=${ROOT:-runs/guzheng/muqlc_repro}
WAIT_FOR=${WAIT_FOR:-lrfix_unetnote}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$ROOT"
EV="$ROOT/_events.log"
log() { echo "$(date -Iseconds) $*" | tee -a "$EV"; "$PY" scripts/make_dashboard.py >/dev/null 2>&1 || true; }

if [ -n "$WAIT_FOR" ]; then
  log "WAIT for tmux session $WAIT_FOR"
  while tmux has-session -t "=$WAIT_FOR" 2>/dev/null; do sleep 120; done
  log "WAIT_DONE"
fi

done_stage() { [ -f "$1/status.json" ] && grep -q '"state": "finished"' "$1/status.json"; }

run_stage() {  # name dir cmd...
  local name=$1 dir=$2; shift 2
  if done_stage "$dir"; then log "SKIP $name"; return; fi
  log "START $name"
  mkdir -p "$dir/logs"
  if "$@" 2>&1 | tee -a "$dir/logs/stdout.log"; then log "DONE $name"; else log "FAILED $name"; exit 1; fi
}

B0="$ROOT/B0_s$SEED"; B1="$ROOT/B1_s$SEED"; ON="$ROOT/onset_s$SEED"
# Paper protocol (Sec. 4.2): seeds 42 / 123 / 3407 are "paired continuation runs ... using the common
# task-adapted initialization" -> set B0_INIT=<shared B0 best.pt> to skip B0 and start B1 from it.
if [ -n "${B0_INIT:-}" ]; then
  B0_CK="$B0_INIT"; log "B0 shared init $B0_CK"
else
  run_stage B0 "$B0" "$PY" -u muqlc/train_activity.py --stage B0 --K 1 --seed "$SEED" --out "$B0" --resume
  B0_CK="$B0/best.pt"
fi
run_stage B1 "$B1" "$PY" -u muqlc/train_activity.py --stage B1 --K 6 --seed "$SEED" --init "$B0_CK" --out "$B1" --resume
run_stage onset "$ON" "$PY" -u muqlc/train_onset.py --b1 "$B1/best.pt" --seed "$SEED" --out "$ON"
log "START eval"
"$PY" -u muqlc/evaluate.py --root "$ROOT" --seed "$SEED" 2>&1 | tee -a "$ROOT/eval_s$SEED.log"
log "DONE eval"
log "PIPELINE_DONE s$SEED"
"$PY" -u muqlc/note_head.py --run "$ON" --seed "$SEED" 2>&1 | tee -a "$ROOT/note_head_s$SEED.log"
log "NOTEHEAD_DONE s$SEED"
