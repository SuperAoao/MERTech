#!/usr/bin/env bash
# Queue of 2026-12-24 (experiments/plan_1224_three_experiments.md): NoteHead ablation -> Tech99 5-fold CV -> HuQin.
# Finished stages are skipped, so the same command resumes after an interruption.
#   tmux new -d -s q1224 'bash muqlc/run_1224.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
export PY=$HOME/miniconda3/envs/muqlc/bin/python CUDA_VISIBLE_DEVICES=0 WAIT_FOR=none_1224
SEEDS="42 123 3407 2026 2027"
EV=runs/_q1224_events.log; mkdir -p runs/_q1224_logs
log() { echo "$(date -Iseconds) $*" | tee -a "$EV"; }
fail() { log "QUEUE_FAILED $*"; exit 1; }

# 1. ablation -----------------------------------------------------------------
log "START ablation"
abl() {  # name seed args...
  local n=$1 s=$2; shift 2
  local o=runs/guzheng/muqlc_repro/onset_s$s/ablation/$n
  [ -f "$o/result.json" ] || "$PY" -u muqlc/note_head.py --run runs/guzheng/muqlc_repro/onset_s$s --seed $s --out $o "$@" \
    > runs/_q1224_logs/abl_${n}_s$s.log 2>&1
}
for s in $SEEDS; do
  abl full $s & abl att $s --pools att & abl mean $s --pools mean & wait
  abl max $s --pools max & abl nolen $s --no_len & wait
  abl pred $s --train_segs pred & abl mix $s --train_segs mix & wait
done
[ "$(ls runs/guzheng/muqlc_repro/onset_s*/ablation/*/result.json | wc -l)" = 35 ] || fail ablation
log "DONE ablation"

notes() {  # root encoder_seed noteseed
  local r=$1/onset_s$2 n=$3
  [ -f "$r/note_head_s$n/result.json" ] || "$PY" -u muqlc/note_head.py --run "$r" --seed "$n" > "$1/note_head_e$2_n$n.log" 2>&1 || return 1
  [ -f "$r/note_head_s$n/combo.json" ] || "$PY" -u muqlc/note_combo.py --run "$r" --seed "$n" > "$1/combo_e$2_n$n.log" 2>&1
}

# 2. Tech99 5-fold CV -----------------------------------------------------------
CV=""
for k in 0 1 2 3 4; do
  R=runs/tech99_cv5/fold$k; export MUQLC_SPLIT=$PWD/data/splits/tech99/cv5_s42_fold$k.json
  mkdir -p $R; CV="$CV $R=$MUQLC_SPLIT"
  log "START cv fold$k"
  [ -f $R/onset_s42/note_head_s42/result.json ] || SEED=42 ROOT=$R bash muqlc/run_all.sh > $R/run.log 2>&1 || fail "cv fold$k"
  for n in $SEEDS; do notes $R 42 $n || fail "cv fold$k notehead $n"; done
  log "DONE cv fold$k"
done
unset MUQLC_SPLIT
for sp in test validation; do
  # every recording is a test recording once; validation groups are only half of the recordings
  "$PY" muqlc/bootstrap_note.py --cv $CV --split $sp --out experiments/analysis/bootstrap_muqlc_cv5_$sp.json \
    > runs/_q1224_logs/boot_cv_$sp.log 2>&1 || fail "cv bootstrap $sp"
done
log "DONE cv"

# 3. HuQin ------------------------------------------------------------------------
export MUQLC_DATASET=huqin; R=runs/huqin_muqlc; mkdir -p $R
for s in $SEEDS; do
  log "START huqin s$s"
  B0=""; [ $s = 42 ] || B0=$R/B0_s42/best.pt
  [ -f $R/onset_s$s/note_head_s$s/result.json ] || B0_INIT=$B0 SEED=$s ROOT=$R bash muqlc/run_all.sh > $R/run_s$s.log 2>&1 || fail "huqin s$s"
  notes $R $s $s || fail "huqin notehead s$s"
  log "DONE huqin s$s"
done
for sp in test validation; do
  "$PY" muqlc/bootstrap_note.py --root $R --split $sp --out experiments/analysis/bootstrap_muqlc_huqin_5seed_$sp.json \
    > runs/_q1224_logs/boot_huqin_$sp.log 2>&1 || fail "huqin bootstrap $sp"
done
log "DONE huqin"
log "QUEUE_DONE"
