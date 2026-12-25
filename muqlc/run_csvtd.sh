#!/usr/bin/env bash
# CSV-TD (synthetic violin), MuQ-LC, fixed split, 5 seeds (experiments/plan_1225_csvtd.md). Starts after the 3-day queue. Resumable.
#   tmux new -d -s qcsvtd 'bash muqlc/run_csvtd.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/miniconda3/envs/muqlc/bin/python; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MUQLC_DATASET=csvtd
R=${CSVTD_ROOT:-runs/csvtd}; A=experiments/analysis; mkdir -p $R/_logs; E=runs/cv3d/_events.log; [ -z "${CSVTD_SMOKE:-}" ] || E=$R/_events.log
log() { echo "$(date -Iseconds) $*" | tee -a $E; }
if [ -z "${CSVTD_SMOKE:-}" ]; then until grep -q MUQLC_QUEUE_DONE $E; do sleep 60; done; fi
fin() { [ -f $1/status.json ] && grep -q '"state": "finished"' $1/status.json; }
act() {  # stage K dir seed log [init]
  fin $3 || "$PY" -u muqlc/train_activity.py --stage $1 --K $2 --seed $4 --out $3 --resume ${6:+--init $6} ${CSVTD_SMOKE:-} >> $R/_logs/$5.log 2>&1 || return 1
  rm -f $3/last.pt  # optimizer state of a finished stage (this queue's own file)
}
one() {  # seed
  local s=$1 l=$R/_logs/s$1.log o=$R/onset_s$1
  [ -f $o/note_head_s$s/combo.json ] && return 0
  act B1 6 $R/B1_s$s $s s$s $R/B0_s42/best.pt || return 1
  [ -f $o/events.json ] || "$PY" -u muqlc/train_onset.py --b1 $R/B1_s$s/best.pt --out $o --seed $s --sampling uniform ${CSVTD_SMOKE:+--epochs 1 --tune_grid small} >> $l 2>&1 || return 1
  [ -f $R/eval_s$s.json ] || "$PY" -u muqlc/evaluate.py --root $R --seed $s >> $l 2>&1 || return 1
  "$PY" -u muqlc/note_head.py --run $o --seed $s ${CSVTD_SMOKE:+--epochs 2} >> $l 2>&1 && "$PY" -u muqlc/note_combo.py --run $o --seed $s >> $l 2>&1
}
SEEDS=${CSVTD_SEEDS:-42 123 3407 2026 2027}
log "START csvtd"
act B0 1 $R/B0_s42 42 B0 || { log "FAILED csvtd B0"; exit 1; }
for s in $SEEDS; do if one $s; then log "DONE csvtd test s$s"; else log "FAILED csvtd test s$s"; fi; done
[ -n "${CSVTD_SMOKE:-}" ] && exit 0
"$PY" muqlc/bootstrap_note.py --root $R --seeds $SEEDS --split test --out $A/bootstrap_muqlc_csvtd_test.json > $R/_logs/boot.log 2>&1 && log "BOOT csvtd ($SEEDS)" || log "FAILED boot csvtd"
"$PY" muqlc/onset_label_oracle.py --root $R --seeds $SEEDS --out $A/onset_label_oracle_muqlc_csvtd_test.json > $R/_logs/orc.log 2>&1 || log "FAILED oracle csvtd"
log "CSVTD_QUEUE_DONE"
