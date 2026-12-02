#!/usr/bin/env bash
# Phase-2 fair / no-PN N×H sweep around L*=1, plus L=2 (historically strong).
# Grid per L: N∈{1,2,3} × H∈{4,8}.
# Reuses: L1_N1_H8, L1_N3_H8 (flat), L2_N1_H8 (Phase-1).
# Resume-safe: skips finished|reuse; resumes incomplete runs that have a ckpt.
#
#   tmux new-session -d -s level_sweep_fair_p2 \
#     "bash /home/azha0131/CodeRepo/MERTech/scripts/run_level_sweep_fair_phase2.sh"
set -euo pipefail

ROOT=/home/azha0131/CodeRepo/MERTech
MANIFEST="$ROOT/runs/guzheng/_level_sweep_fair_phase2/manifest.json"
LOG="$ROOT/runs/guzheng/_level_sweep_fair_phase2.log"
STATE_DIR="$ROOT/runs/guzheng/_level_sweep_fair_phase2"
mkdir -p "$STATE_DIR"
exec > >(tee -a "$LOG") 2>&1

source /home/azha0131/miniconda3/etc/profile.d/conda.sh
conda activate guzheng
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

echo "===== LEVEL_SWEEP_FAIR_PHASE2 START $(date -Iseconds) ====="
echo "L∈{1,2}  N∈{1,2,3}  H∈{4,8}  (L*=1 + L=2 supplement)"
echo "manifest: $MANIFEST"
echo "log: $LOG"

wait_gpu() {
  echo "===== WAIT GPU (other train/ocer) $(date -Iseconds) ====="
  while pgrep -f "scripts/train.py" >/dev/null \
    || pgrep -f "scripts/eval_ocer_decoders.py" >/dev/null; do
    # Ignore our own wait loop; only block on actual workers.
    # pgrep matches any train.py including none of ours after kill.
    echo "still busy $(date -Iseconds)"
    sleep 120
  done
  echo "===== GPU FREE $(date -Iseconds) ====="
}

set_status() {
  local id="$1"
  local status="$2"
  python3 - "$MANIFEST" "$id" "$status" <<'PY'
import json, sys
from pathlib import Path
path, cid, status = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
data = json.loads(path.read_text())
for c in data["cells"]:
    if c["id"] == cid:
        c["status"] = status
        break
else:
    raise SystemExit(f"cell not found: {cid}")
path.write_text(json.dumps(data, indent=2) + "\n")
print(f"manifest {cid} -> {status}")
PY
}

has_finished_train() {
  local run_dir="$1"
  local meta="$ROOT/$run_dir/run_meta.json"
  [[ -f "$meta" ]] || return 1
  python3 - "$meta" <<'PY'
import json, sys
m = json.loads(open(sys.argv[1]).read())
raise SystemExit(0 if m.get("status") == "finished" else 1)
PY
}

has_ckpt() {
  local run_dir="$1"
  compgen -G "$ROOT/$run_dir/best_e_*" > /dev/null
}

has_ocer() {
  local run_dir="$1"
  [[ -f "$ROOT/$run_dir/ocer_decoders/summary.json" ]]
}

eval_ocer() {
  local run_dir="$1"
  local model="$2"
  if has_ocer "$run_dir"; then
    echo "===== SKIP OCER (exists) $model ====="
    return 0
  fi
  echo "===== OCER $model ====="
  python -u scripts/eval_ocer_decoders.py \
    --run "$ROOT/$run_dir" \
    --calib-split validation \
    --model-name "$model" \
    --seed 42
}

train_one() {
  local id="$1"
  local cfg="$2"
  local run_dir="$3"
  local model="$4"

  if has_finished_train "$run_dir"; then
    echo "===== SKIP TRAIN (finished) $id ====="
    set_status "$id" "finished"
  else
    wait_gpu
    set_status "$id" "running"
    mkdir -p "$ROOT/$run_dir"
    local resume_args=()
    if has_ckpt "$run_dir"; then
      echo "===== TRAIN (resume) $id cfg=$cfg ====="
      resume_args=(--resume)
    else
      echo "===== TRAIN $id cfg=$cfg ====="
    fi
    if python -u scripts/train.py \
      --config "$ROOT/$cfg" \
      --run-dir "$ROOT/$run_dir" \
      --no-test \
      "${resume_args[@]+"${resume_args[@]}"}"; then
      set_status "$id" "finished"
      echo "===== TRAIN DONE $id $(date -Iseconds) ====="
    else
      set_status "$id" "failed"
      echo "===== TRAIN FAILED $id $(date -Iseconds) ====="
      return 1
    fi
  fi

  eval_ocer "$run_dir" "$model"
}

echo "===== REUSE OCER PASS ====="
# Drive reuse cells from manifest
python3 - "$MANIFEST" <<'PY'
import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text())
for c in data["cells"]:
    if c.get("action") == "reuse":
        print(c["id"], c["run_dir"], c["id"].replace("_", ""))
PY

while read -r id run_dir model; do
  [[ -z "${id:-}" ]] && continue
  eval_ocer "$run_dir" "$model" || true
  set_status "$id" "reuse"
done < <(python3 - "$MANIFEST" <<'PY'
import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text())
for c in data["cells"]:
    if c.get("action") == "reuse":
        print(c["id"], c["run_dir"], c["id"].replace("_", ""))
PY
)

# Train all action=train cells in manifest order
while read -r id cfg run_dir model; do
  [[ -z "${id:-}" ]] && continue
  train_one "$id" "$cfg" "$run_dir" "$model"
done < <(python3 - "$MANIFEST" <<'PY'
import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text())
for c in data["cells"]:
    if c.get("action") == "train":
        print(c["id"], c["config"], c["run_dir"], c["id"].replace("_", ""))
PY
)

echo "===== LEVEL_SWEEP_FAIR_PHASE2_COMPLETE $(date -Iseconds) ====="
echo "Compare Prior event MA across L1/L2 × N×H; pick best (N*,H*) per L and overall."
touch "$STATE_DIR/PHASE2_DONE"
