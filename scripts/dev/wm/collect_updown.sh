#!/bin/bash
# 2026-12-11: teacher-run recordings (obj_misc style, extra RAM fields) where two of the 8 plans of every branch point
# hold up / down first (--updown-plans): pipe and door entries for the world model. Usage: collect_updown.sh HH:MM [workers]
cd "$(dirname "$0")/../../.." || exit 1
echo 1000 > /proc/self/oom_score_adj
export PYTHONPATH=scripts
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part train --objects --updown-plans \
  --out runs/smw/obj_updown --workers "${2:-8}" --until "$1" 2>&1 | tee -a runs/smw/obj_updown_collect.log
