#!/usr/bin/env bash
# GOAT electric guitar, MuQ-LC, fixed split, 5 seeds (experiments/plan_1226_goat.md). Resumable. WAIT: tmux sessions to wait for.
#   tmux new -d -s qgoatq 'WAIT="..." bash muqlc/run_goat.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/miniconda3/envs/muqlc/bin/python; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MUQLC_DATASET=goat
R=${GOAT_ROOT:-runs/goat/muqlc}; mkdir -p $R/_logs; E=$R/_events.log
log() { echo "$(date -Iseconds) $*" | tee -a $E; }
for w in ${WAIT:-}; do while tmux has-session -t "=$w" 2>/dev/null; do sleep 60; done; done
until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 9500 ]; do sleep 30; done
fin() { [ -f $1/status.json ] && grep -q '"state": "finished"' $1/status.json; }
act() {  # stage K dir seed log [init]
  fin $3 || "$PY" -u muqlc/train_activity.py --stage $1 --K $2 --seed $4 --out $3 --resume ${6:+--init $6} ${GOAT_SMOKE:-} >> $R/_logs/$5.log 2>&1 || return 1
  rm -f $3/last.pt  # optimizer state of a finished stage (this queue's own file)
}
one() {  # seed
  local s=$1 l=$R/_logs/s$1.log o=$R/onset_s$1
  [ -f $o/note_head_s$s/combo.json ] && return 0
  act B1 6 $R/B1_s$s $s s$s $R/B0_s42/best.pt || return 1
  [ -f $o/events.json ] || "$PY" -u muqlc/train_onset.py --b1 $R/B1_s$s/best.pt --out $o --seed $s --sampling uniform ${GOAT_SMOKE:+--epochs 1 --tune_grid small} >> $l 2>&1 || return 1
  [ -f $R/eval_s$s.json ] || "$PY" -u muqlc/evaluate.py --root $R --seed $s >> $l 2>&1 || return 1
  "$PY" -u muqlc/note_head.py --run $o --seed $s ${GOAT_SMOKE:+--epochs 2} >> $l 2>&1 && "$PY" -u muqlc/note_combo.py --run $o --seed $s >> $l 2>&1
}
SEEDS=${GOAT_SEEDS:-42 123 3407 2026 2027}
log "START goat"
act B0 1 $R/B0_s42 42 B0 || { log "FAILED goat B0"; exit 1; }
for s in $SEEDS; do if one $s; then log "DONE goat test s$s"; else log "FAILED goat test s$s"; fi; done
[ -n "${GOAT_SMOKE:-}" ] && exit 0
"$PY" muqlc/bootstrap_note.py --root $R --seeds $SEEDS --split test --out $R/bootstrap_muqlc_goat_test.json > $R/_logs/boot.log 2>&1 && log "BOOT goat ($SEEDS)" || log "FAILED boot goat"
"$PY" muqlc/onset_label_oracle.py --root $R --seeds $SEEDS --out $R/onset_label_oracle_muqlc_goat_test.json > $R/_logs/orc.log 2>&1 || log "FAILED oracle goat"
log "GOAT_QUEUE_DONE"
