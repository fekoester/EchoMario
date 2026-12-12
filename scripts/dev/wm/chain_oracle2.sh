#!/bin/bash
# 2026-12-12: the audited oracle (oracle2.py: 19 buttons, door / pipe plans, stall mode, more patience) on the held-out
# levels of every fold, to compare with the old oracle (oracle_p24*.json). CPU only. Compare:
#   python3 scripts/dev/wm/oracle_compare.py
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
for k in ${FOLDS:-0 1 2 3}; do
  O=runs/smw/wm_f0/oracle2_f$k.json
  [ -f $O ] && { log "fold $k exists"; continue; }
  log "oracle2 fold $k"
  PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python -W ignore scripts/dev/wm/oracle2.py --fold $k --workers ${W:-14} --out $O
done
log "CHAIN ORACLE2 DONE"
