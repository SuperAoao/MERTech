#!/usr/bin/env bash
# GOAT, MERT baseline, extra seeds 2028 2029 (experiments/plan_1226_goat.md, change of 2026-12-27). Supplementary: the
# 3-seed result of run_goat_mert.sh stays the primary one. Resumable. Arguments: seeds. WAIT: tmux sessions to wait for.
set -uo pipefail
cd "$(dirname "$0")/.."
G=$HOME/miniconda3/envs/guzheng/bin/python; N=runs/goat; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
log() { echo "$(date -Iseconds) $*" >> $N/_events.log; }
for w in ${WAIT:-}; do while tmux has-session -t "=$w" 2>/dev/null; do sleep 60; done; done
log "START goat mert extra seeds $*"
for s in "$@"; do
  R=$N/goat/mertech_baseline_s$s
  exec 9> $N/.lock_s$s; flock -n 9 || { log "SKIP goat s$s (another worker has it)"; continue; }
  [ -f $R/note_cache/last_model/test.pkl ] && { log "SKIP goat s$s (finished)"; continue; }
  # train.py needs a clean tree; a training job needs about 8.5 GB
  until [ -z "$(git status --porcelain)" ] && [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 9500 ]; do sleep 30; done
  PROTOCOL=goat QUEUE="mertech_baseline:$s" RUNS_SUBDIR=goat bash scripts/run_queue.sh > /dev/null 2>&1
  grep -q '"status": "finished"' $R/run_meta.json 2>/dev/null || { log "FAILED goat mertech_baseline s$s"; continue; }
  "$G" -c "import torch; x=torch.load('$R/last.pt', map_location='cpu'); print('epoch', x['epoch']); torch.save(x['model'], '$R/last_model')" >> $N/_cache.log 2>&1 &&
  "$G" scripts/note_cache.py --run $R --splits validation test >> $N/_cache.log 2>&1 &&
  "$G" scripts/note_cache.py --run $R --checkpoint last_model --splits validation test >> $N/_cache.log 2>&1 && log "DONE goat mertech_baseline s$s" || { log "FAILED cache goat s$s"; continue; }
done
for t in 42 2026 2027 2028 2029; do [ -f $N/goat/mertech_baseline_s$t/note_cache/last_model/test.pkl ] || { log "WAITING goat 5 seeds (s$t missing)"; exit 0; }; done
for c in last selected; do  # outputs stay in runs/ (tree clean)
  CUDA_VISIBLE_DEVICES="" "$G" scripts/bootstrap_readout_goat.py --ckpt $c --seeds 42 2026 2027 2028 2029 --out $N/readout_goat_mert_5seed_${c}_test.json > $N/_boot_5seed_$c.log 2>&1 || log "FAILED boot goat 5 seeds $c"
done; log "BOOT goat mert 5 seeds"
