#!/bin/bash
# Full held-out evaluation of an object world model (all test branch points, every level), once its weights exist.
#   scripts/dev/wm/obj_eval.sh runs/smw/obj_f0/models/owm1.npz
cd "$(dirname "$0")/../../.." || exit 1
W=$1
until [ -f "$W" ]; do sleep 30; done
sleep 20
PYTHONPATH=scripts env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ~/venvs/rocm/bin/python -W ignore scripts/smw_obj_train.py --eval "$W" --test-plans 10000000 2>&1 | tee "${W%.npz}_eval.log" | grep -aE "^   |Error|Traceback"
echo "$(date '+%H:%M') OBJ EVAL DONE"
