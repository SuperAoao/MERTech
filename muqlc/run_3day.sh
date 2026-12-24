#!/usr/bin/env bash
# 3-day queue, MuQ-LC part (experiments/plan_1224_3day.md). Resumable: finished stages are skipped.
#   tmux new -d -s q3day 'bash muqlc/run_3day.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/miniconda3/envs/muqlc/bin/python; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
N=runs/cv3d; L=$N/_logs; A=experiments/analysis; mkdir -p $L
log() { echo "$(date -Iseconds) $*" | tee -a $N/_events.log; }
fin() { [ -f $1/status.json ] && grep -q '"state": "finished"' $1/status.json; }
act() {  # stage K dir seed [init]
  fin $3 || "$PY" -u muqlc/train_activity.py --stage $1 --K $2 --seed $4 --out $3 --resume ${5:+--init $5} >> $L/$6.log 2>&1 || return 1
  rm -f $3/last.pt  # optimizer state of a finished stage (this queue's own file)
}
one() {  # ds fold seed b0 sampling
  local R=$N/$1/fold$2 s=$3 t=$1_f$2_s$3
  [ -f $R/onset_s$s/note_head_s$s/combo.json ] && return 0
  act B1 6 $R/B1_s$s $s $4 $t || return 1
  [ -f $R/onset_s$s/events.json ] || "$PY" -u muqlc/train_onset.py --b1 $R/B1_s$s/best.pt --out $R/onset_s$s --seed $s --sampling $5 >> $L/$t.log 2>&1 || return 1
  [ -f $R/eval_s$s.json ] || "$PY" -u muqlc/evaluate.py --root $R --seed $s >> $L/$t.log 2>&1 || return 1
  "$PY" -u muqlc/note_head.py --run $R/onset_s$s --seed $s >> $L/$t.log 2>&1 &&
  "$PY" -u muqlc/note_combo.py --run $R/onset_s$s --seed $s >> $L/$t.log 2>&1
}
cv() {  # ds splitdir sampling seeds
  local ds=$1 sp=$2 sm=$3 seeds=$4 k s
  for s in $seeds; do for k in 0 1 2 3 4; do
    export MUQLC_SPLIT=$PWD/data/splits/$sp/cv5_s42_fold$k.json; mkdir -p $N/$ds/fold$k
    local b0=$N/$ds/fold$k/B0_s42
    if [ $ds = tech99 ]; then b0=runs/tech99_cv5/fold$k/B0_s42; else act B0 1 $b0 42 "" ${ds}_f${k}_B0 || { log "FAILED $ds fold$k B0"; continue; }; fi
    if one $ds $k $s $b0/best.pt $sm; then log "DONE $ds fold$k s$s"; else log "FAILED $ds fold$k s$s"; fi
  done; done; unset MUQLC_SPLIT
}
boot() {  # ds splitdir seeds
  local c="" k; for k in 0 1 2 3 4; do c="$c $N/$1/fold$k=$PWD/data/splits/$2/cv5_s42_fold$k.json"; done
  export MUQLC_SPLIT=$PWD/data/splits/$2/cv5_s42_fold0.json
  "$PY" muqlc/bootstrap_note.py --cv $c --paired --seeds $3 --split test --out $A/bootstrap_muqlc_cv3d_$1_test.json > $L/boot_$1.log 2>&1 &
  "$PY" muqlc/onset_label_oracle.py --cv $c --paired --seeds $3 --out $A/onset_label_oracle_muqlc_cv3d_$1_test.json > $L/orc_$1.log 2>&1 &
  wait; unset MUQLC_SPLIT; [ -f $A/bootstrap_muqlc_cv3d_$1_test.json ] && log "BOOT $1 ($3)" || log "FAILED boot $1"
}
S5="42 123 3407 2026 2027"
log "START queue"
export MUQLC_DATASET=huqin; cv huqin huqin uniform "$S5"; boot huqin huqin "$S5"
export MUQLC_DATASET=tech99
for k in 0 1 2 3 4; do mkdir -p $N/tech99/fold$k; [ -e $N/tech99/fold$k/onset_s42 ] || ln -s "$PWD/runs/muqlc_nms80/cv5/fold$k/onset_s42" $N/tech99/fold$k/onset_s42; done
cv tech99 tech99 paper "123 3407"; boot tech99 tech99 "42 123 3407"
export MUQLC_DATASET=eg; cv eg eg_solo uniform "$S5"; boot eg eg_solo "$S5"
export MUQLC_DATASET=tech99; cv tech99 tech99 paper "2026 2027"; boot tech99 tech99 "$S5"
log "MUQLC_QUEUE_DONE"
