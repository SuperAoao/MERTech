#!/usr/bin/env bash
# Keep experiments/dashboard.html fresh (live epochs / ETA) every 10 minutes.
#   tmux new -d -s dashboard 'bash scripts/dashboard_loop.sh'
cd "$(dirname "$0")/.."
while true; do
  /home/azha0131/miniconda3/bin/python3 scripts/make_dashboard.py >/dev/null 2>&1
  sleep 600
done
