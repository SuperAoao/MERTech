#!/usr/bin/env bash
# Missing 5-fold runs (experiments/plan_1228_cv5_fill.md). Resumable. Several workers may run it: every item has a lock.
#   WAIT="sessions to wait for" bash scripts/run_cv5_fill.sh        Outputs: runs/cv5_fill (tree stays clean)
set -uo pipefail
cd "$(dirname "$0")/.."
G=$HOME/miniconda3/envs/guzheng/bin/python; P=$HOME/miniconda3/envs/muqlc/bin/python; O=$PWD/runs/cv5_fill; mkdir -p $O
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8; SEEDS="42 123 3407 2026 2027"
log() { echo "$(date -Iseconds) $*" >> $O/_events.log; }
mert() {  # dataset fold
  local d=$1 k=$2 sub=goat p=goat_cv_fold$2; [ $d = tech99 ] && { sub=guzheng; p=tech99_cv_fold$k; }
  local R=runs/$sub/$p/mertech_baseline_s42 C=runs/$sub/$p/mertech_baseline_s42/note_cache/last_model H=$O/heads/${d}cv_fold$k; mkdir -p $O/heads
  until [ -z "$(git status --porcelain)" ] && [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 9500 ]; do sleep 30; done
  PROTOCOL=$p QUEUE="mertech_baseline:42" RUNS_SUBDIR=$sub bash scripts/run_queue.sh > /dev/null 2>&1
  grep -q '"status": "finished"' $R/run_meta.json 2>/dev/null || return 1
  "$G" -c "import torch; x=torch.load('$R/last.pt', map_location='cpu'); print('epoch', x['epoch']); torch.save(x['model'], '$R/last_model')" &&
  "$G" scripts/note_cache.py --run $R --splits validation test && "$G" scripts/note_cache.py --run $R --checkpoint last_model --splits train validation test &&
  "$G" scripts/note_residual_mert.py train --run $R --seed 42 --out $H; local r=$?; rm -f $C/train.pkl; return $r
}
mert_final() {  # dataset, once all 5 folds are done
  for c in last selected; do CUDA_VISIBLE_DEVICES="" "$G" scripts/bootstrap_readout_cv_mert.py --dataset $1 --ckpt $c --out $O/readout_cv_mert_${1}_${c}_test.json > $O/_boot_$1_$c.log 2>&1 || return 1; done
  [ -f $O/correction_mert_$1.json ] || "$G" scripts/note_residual_mert.py test --set cv --only ${1}_cv --heads $O/heads --out $O/correction_mert_$1.json > $O/_correction_$1.log 2>&1
}
muqlc_goat() {
  local cv="" k; export MUQLC_DATASET=goat
  for k in 0 1 2 3 4; do
    MUQLC_SPLIT=$PWD/data/splits/goat/cv5_s42_fold$k.json GOAT_ROOT=runs/cv3d/goat/fold$k bash muqlc/run_goat.sh || return 1
    for s in $SEEDS; do [ -f runs/cv3d/goat/fold$k/onset_s$s/note_head_s$s/combo.json ] || return 1; done
    cv="$cv runs/cv3d/goat/fold$k=$PWD/data/splits/goat/cv5_s42_fold$k.json"; log "FOLD muqlc goat $k"
  done
  "$P" muqlc/bootstrap_note.py --cv $cv --paired --seeds $SEEDS --split test --out $O/bootstrap_muqlc_goat_cv_test.json &&
  "$P" muqlc/bootstrap_note.py --cv $cv --paired --piece --seeds $SEEDS --split test --out $O/bootstrap_song_muqlc_goat_cv_test.json &&
  "$P" muqlc/note_head_ctx.py --roots $cv --variants all_res --out $O/heads_muqlc_goat &&
  "$P" muqlc/note_residual_test.py --roots $cv --heads $O/heads_muqlc_goat --split test --boot_seed 3 --out $O/correction_muqlc_goat.json
}
for w in ${WAIT:-}; do while tmux has-session -t "=$w" 2>/dev/null; do sleep 60; done; done
log "START worker $$"
for it in tech99:0 tech99:1 tech99:2 tech99:3 tech99:4 muqlc:goat goat:0 goat:1 goat:2 goat:3 goat:4; do
  d=${it%%:*}; k=${it##*:}; [ -f $O/done_${d}_$k ] && continue
  exec 9> $O/.lock_${d}_$k; flock -n 9 || continue  # another worker has it
  [ -f $O/done_${d}_$k ] && continue
  if [ $d = muqlc ]; then muqlc_goat > $O/_muqlc_goat.log 2>&1; else mert $d $k > $O/_${d}_$k.log 2>&1; fi
  if [ $? = 0 ]; then touch $O/done_${d}_$k; log "DONE cv5 $it"; else log "FAILED cv5 $it"; continue; fi
  if [ $d != muqlc ] && [ "$(ls $O/done_${d}_? 2>/dev/null | wc -l)" = 5 ]; then mert_final $d && log "BOOT cv5 $d" || log "FAILED boot cv5 $d"; fi
done
log "WORKER END $$"
