#!/bin/bash
# Live view of the newest progress line of every log in a folder: scripts/dev/wm/progress.sh runs/smw/wm_f0/change
cd "$(dirname "$0")/../../.." || exit 1
while true; do
  clear; date
  for f in "$1"/*.log; do
    [ -e "$f" ] || continue
    echo "== $(basename "$f")"
    tr '\r' '\n' < "$f" | grep -aE "epoch|^   test:" | tail -2 | cut -c1-200
  done
  sleep 5
done
