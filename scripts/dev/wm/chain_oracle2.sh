#!/bin/bash
# 2026-12-12: the audited oracle (oracle2.py: 19 buttons, door / pipe plans, stall mode, more patience) on the 128
# held-out episodes of all 4 folds in one worker pool (fold 0 first), saved after every episode to
# runs/smw/wm_f0/oracle2_all.json (rerun = resume); every decision kept for think videos / button counts in
# runs/smw/videos/think/oracle2 (ROM-derived replays: never commit). CPU only. Compare: python3 scripts/dev/wm/oracle_compare.py
cd "$(dirname "$0")/../../.." || exit 1
echo "$(date '+%a %H:%M:%S') oracle2 folds ${FOLDS:-0,1,2,3}"
PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python -W ignore scripts/dev/wm/oracle2.py --folds ${FOLDS:-0,1,2,3} \
  --workers ${W:-14} --think runs/smw/videos/think/oracle2 --out runs/smw/wm_f0/oracle2_all.json
echo "$(date '+%a %H:%M:%S') CHAIN ORACLE2 DONE"
