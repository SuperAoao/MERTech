#!/usr/bin/env bash
# Correction head on MERT (experiments/plan_1227_vote_residual_mert.md): train features -> 15 heads (validation) -> one test.
# Resumable, 3 heads at a time. WAIT: tmux sessions to wait for. Outputs in runs/nh_mert.
set -uo pipefail
cd "$(dirname "$0")/.."
export G=$HOME/miniconda3/envs/guzheng/bin/python O=runs/nh_mert CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4; mkdir -p $O
log() { echo "$(date -Iseconds) $*" >> $O/_events.log; }
one() {  # run name seed
  [ -f $O/$2.json ] && return 0
  local C=$1/note_cache/last_model
  [ -f $1/last_model ] && [ -f $C/validation.pkl ] && [ -f $C/test.pkl ] || { log "FAILED $2 (model or caches missing)"; return 1; }
  "$G" scripts/note_cache.py --run $1 --checkpoint last_model --splits train > $O/_cache_$2.log 2>&1 &&
  "$G" scripts/note_residual_mert.py train --run $1 --seed $3 --out $O/$2 > $O/_train_$2.log 2>&1; local r=$?
  rm -f $C/train.pkl  # made above, about 1 GB, can be rebuilt
  [ $r = 0 ] && log "HEAD $2" || log "FAILED $2"; return $r
}
export -f log one
for w in ${WAIT:-}; do while tmux has-session -t "=$w" 2>/dev/null; do sleep 60; done; done
until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 12000 ]; do sleep 30; done
log "START correction head on MERT"
"$G" scripts/note_residual_mert.py jobs | xargs -P 3 -L 1 bash -c 'one "$@"' _ || { log "FAILED correction head: heads missing, test not run"; exit 1; }
[ -f $O/test.json ] || "$G" scripts/note_residual_mert.py test --heads $O --out $O/test.json > $O/_test.log 2>&1 && log "DONE correction head on MERT" || log "FAILED correction head test"
