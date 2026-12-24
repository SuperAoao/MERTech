#!/usr/bin/env bash
# EG-Solo 5-fold CV, MERT baseline + NoteHead (note_or), seed 42 (experiments/plan_1224_3day.md). Resumable.
#   tmux new -d -s qegmert 'bash scripts/run_eg_mert.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
G=$HOME/miniconda3/envs/guzheng/bin/python; N=runs/eg_solo; export CUDA_VISIBLE_DEVICES=0
log() { echo "$(date -Iseconds) $*" >> $N/_events.log; }
log "START eg mert"
for m in mertech_baseline mertech_baseline_note_or; do for k in 0 1 2 3 4; do
  PROTOCOL=eg_cv_fold$k QUEUE="$m:42" RUNS_SUBDIR=eg_solo bash scripts/run_queue.sh > /dev/null 2>&1
  R=$N/eg_cv_fold$k/${m}_s42
  if grep -q '"status": "finished"' $R/run_meta.json 2>/dev/null; then
    "$G" scripts/note_cache.py --run $R --splits validation test >> $N/_cache.log 2>&1 && log "DONE eg fold$k $m" || log "FAILED cache fold$k $m"
  else log "FAILED eg fold$k $m"; fi
done; done
for s in test validation; do "$G" scripts/bootstrap_cv_mert.py --split $s --out experiments/analysis/bootstrap_cv_mert_eg_$s.json >> $N/_boot.log 2>&1 && log "BOOT eg $s" || log "FAILED boot eg $s"; done
log "EG_MERT_DONE"
