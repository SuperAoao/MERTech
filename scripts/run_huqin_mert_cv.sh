#!/usr/bin/env bash
# HuQin 5-fold CV, MERT baseline, seed 42 (experiments/plan_1225_huqin_mert_cv.md). Resumable. Two workers share the folds:
#   tmux new -d -s qhqA 'WAIT="q3day qcsvtd" bash scripts/run_huqin_mert_cv.sh 0 1 2'
#   tmux new -d -s qhqB 'WAIT="qegmert" bash scripts/run_huqin_mert_cv.sh 3 4'
set -uo pipefail
cd "$(dirname "$0")/.."
G=$HOME/miniconda3/envs/guzheng/bin/python; N=runs/huqin; A=experiments/analysis; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
log() { echo "$(date -Iseconds) $*" >> $N/_cv_events.log; }
for w in ${WAIT:-}; do while tmux has-session -t "=$w" 2>/dev/null; do sleep 60; done; done
log "START huqin mert folds $*"
for k in "$@"; do
  R=$N/huqin_cv_fold$k/mertech_baseline_s42
  # train.py needs a clean tree; a training job needs about 8.5 GB
  until [ -z "$(git status --porcelain)" ] && [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 9500 ]; do sleep 30; done
  PROTOCOL=huqin_cv_fold$k QUEUE="mertech_baseline:42" RUNS_SUBDIR=huqin bash scripts/run_queue.sh > /dev/null 2>&1
  grep -q '"status": "finished"' $R/run_meta.json 2>/dev/null || { log "FAILED huqin fold$k mertech_baseline"; continue; }
  "$G" -c "import torch; x=torch.load('$R/last.pt', map_location='cpu'); print('epoch', x['epoch']); torch.save(x['model'], '$R/last_model')" >> $N/_cv_cache.log 2>&1 &&
  "$G" scripts/note_cache.py --run $R --splits validation test >> $N/_cv_cache.log 2>&1 &&
  "$G" scripts/note_cache.py --run $R --checkpoint last_model --splits validation test >> $N/_cv_cache.log 2>&1 && log "DONE huqin fold$k mertech_baseline" || log "FAILED cache huqin fold$k"
done
if [ "$(grep -oE 'DONE huqin fold[0-9]' $N/_cv_events.log | sort -u | wc -l)" = 5 ]; then
  for c in last selected; do for s in test validation; do
    CUDA_VISIBLE_DEVICES="" "$G" scripts/bootstrap_readout_cv_mert.py --dataset huqin --ckpt $c --split $s --out $A/readout_cv_mert_huqin_${c}_$s.json >> $N/_cv_boot.log 2>&1 && log "BOOT huqin $c $s" || log "FAILED boot huqin $c $s"
  done; done; log "HUQIN_MERT_CV_DONE"
fi
