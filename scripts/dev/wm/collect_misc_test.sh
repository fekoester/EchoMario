#!/bin/bash
# Held-out levels with the extra RAM fields (2026-12-10), for evaluating models that use them.
#   scripts/dev/wm/collect_misc_test.sh UNTIL WORKERS   -> runs/smw/obj_misc/test
cd "$(dirname "$0")/../../.." || exit 1
echo 1000 > /proc/self/oom_score_adj
export PYTHONPATH=scripts
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part test --objects --out runs/smw/obj_misc \
  --workers "${2:-2}" --until "$1" 2>&1 | tee runs/smw/obj_misc_collect_test.log
