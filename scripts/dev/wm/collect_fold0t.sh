#!/bin/bash
# 2026-12-11: teacher-run recordings (objects + extra RAM fields) of fold 0's 16 HELD-OUT levels, as training data for
# the models of folds 1-3 (which hold out other levels). Separate folder: never used to train a fold-0 model.
# Usage: collect_fold0t.sh HH:MM [workers]
cd "$(dirname "$0")/../../.." || exit 1
echo 1000 > /proc/self/oom_score_adj
export PYTHONPATH=scripts
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part test --objects --out runs/smw/obj_misc_t \
  --workers "${2:-12}" --until "$1" 2>&1 | tee -a runs/smw/obj_misc_t_collect.log
