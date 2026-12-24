#!/usr/bin/env bash
# Rerun of every MuQ-LC event result with the corrected NMS (experiments/plan_1224_nms_fix.md).
#   bash muqlc/run_nms80.sh onset_ab | rest <uniform|paper>
set -uo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/miniconda3/envs/muqlc/bin/python; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
SEEDS="42 123 3407 2026 2027"; N=runs/muqlc_nms80; L=$N/_logs; mkdir -p $L
log() { echo "$(date -Iseconds) $*" | tee -a $N/_events.log; }
onset() {  # old_root new_root seed sampling
  local o=$1/onset_s$3 d=$2/onset_s$3
  [ -f $d/events.json ] && return 0
  mkdir -p $d; [ -e $d/cache ] || ln -s "$PWD/$o/cache" $d/cache
  "$PY" -u muqlc/train_onset.py --b1 $1/B1_s$3/best.pt --out $d --seed $3 --sampling $4 > $L/onset_$(echo $2 | tr / _)_s$3.log 2>&1 \
    || { log "FAILED onset $d"; return 1; }
}
notes() {  # root encoder_seed note_seed
  local r=$1/onset_s$2 g=$L/note_$(echo $1 | tr / _)_e$2_n$3.log
  { [ -f $r/note_head_s$3/result.json ] || "$PY" -u muqlc/note_head.py --run $r --seed $3 > $g 2>&1; } &&
  { [ -f $r/note_head_s$3/combo.json ] || "$PY" -u muqlc/note_combo.py --run $r --seed $3 >> $g 2>&1; } || { log "FAILED note $r $3"; return 1; }
}
case $1 in
onset_ab)
  for v in uniform paper; do
    log "START onset $v"; for s in $SEEDS; do onset runs/guzheng/muqlc_repro $N/tech99_$v $s $v & done; wait; log "DONE onset $v"
  done;;
rest)
  V=$2; T=$N/tech99_$V
  log "START rest ($V)"
  for s in $SEEDS; do notes $T $s $s & done; wait
  for k in 0 1 2 3 4; do ( export MUQLC_SPLIT=$PWD/data/splits/tech99/cv5_s42_fold$k.json; onset runs/tech99_cv5/fold$k $N/cv5/fold$k 42 $V ) & done; wait
  for n in $SEEDS; do
    for k in 0 1 2 3 4; do ( export MUQLC_SPLIT=$PWD/data/splits/tech99/cv5_s42_fold$k.json; notes $N/cv5/fold$k 42 $n ) & done; wait
  done
  ( export MUQLC_DATASET=huqin
    for s in $SEEDS; do onset runs/huqin_muqlc $N/huqin $s uniform & done; wait
    for s in $SEEDS; do notes $N/huqin $s $s & done; wait )
  log "START bootstrap"
  CV=""; for k in 0 1 2 3 4; do CV="$CV $N/cv5/fold$k=$PWD/data/splits/tech99/cv5_s42_fold$k.json"; done
  A=experiments/analysis
  for sp in test validation; do
    "$PY" muqlc/bootstrap_note.py --root $T --split $sp --out $A/bootstrap_muqlc_nms80_tech99_$sp.json > $L/boot_tech99_$sp.log 2>&1 &
    "$PY" muqlc/bootstrap_note.py --cv $CV --split $sp --out $A/bootstrap_muqlc_nms80_cv5_$sp.json > $L/boot_cv5_$sp.log 2>&1 &
    MUQLC_DATASET=huqin "$PY" muqlc/bootstrap_note.py --root $N/huqin --split $sp --out $A/bootstrap_muqlc_nms80_huqin_$sp.json > $L/boot_huqin_$sp.log 2>&1 &
  done; wait
  log "START ablation"
  abl() { local o=$T/onset_s$1/ablation/$2 s=$1 n=$2; shift 2
    [ -f $o/result.json ] || "$PY" -u muqlc/note_head.py --run $T/onset_s$s --seed $s --out $o "$@" > $L/abl_${n}_s$s.log 2>&1 || log "FAILED abl $n $s"; }
  each() { for s in $SEEDS; do abl $s "$@" & done; wait; }
  each full; each att --pools att; each mean --pools mean; each max --pools max; each nolen --no_len
  each pred --train_segs pred; each mix --train_segs mix
  log "QUEUE_DONE";;
esac
