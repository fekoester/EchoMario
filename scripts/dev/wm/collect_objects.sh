#!/bin/bash
# Object world-model data (2026-12-07): branch plans along A* runs with every object recorded after every decision.
#   scripts/dev/wm/collect_objects.sh END_TRAIN END_TEST   -> runs/smw/obj_f0/{train,test}
# Side job: marked as the first victim for earlyoom (oom_score_adj 1000).
cd "$(dirname "$0")/../../.." || exit 1
echo 1000 > /proc/self/oom_score_adj
export PYTHONPATH=scripts
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part test --objects --out runs/smw/obj_f0 --workers 4 \
  --until "$2" > runs/smw/obj_collect_test.log 2>&1 &
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part train --objects --out runs/smw/obj_f0 --workers 10 \
  --until "$1" 2>&1 | tee runs/smw/obj_collect_train.log
wait
