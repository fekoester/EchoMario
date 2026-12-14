#!/bin/bash
# First object world model (2026-12-07): after the object collection (CPU) is done (runs next to the change test's play tests, which need little GPU),
# train on up to 9M object frames (3 epochs), then a play test with the object planner (held-out + training levels).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for the object collection ..."
until ! pgrep -f "[s]mw_wm_collect.py" > /dev/null; do sleep 30; done
log "object data: $(ls runs/smw/obj_f0/train | wc -l) train files, $(ls runs/smw/obj_f0/test | wc -l) test files"
$GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out runs/smw/obj_f0/models --tag owm1 --epochs 3 --batch 512 \
  --max-frames 9000000 2>&1 | tee runs/smw/obj_f0/owm1.log | tr '\r' '\n' | grep --line-buffered -aE "^   |transitions|saved|Error|Traceback"
[ -f runs/smw/obj_f0/models/owm1.npz ] || { log "no model"; exit 1; }
$GPU scripts/smw_wm_play.py runs/smw/obj_f0/models/owm1.npz --obj --workers 8 --plans 128 --cem 0 --mutations 8 \
  --tag std > runs/smw/obj_f0/owm1_play.log 2>&1
log "owm1 play: $(grep -aE '^(test|train):' runs/smw/obj_f0/owm1_play.log | tr '\n' ' ')"
log "OBJ FIRST DONE"
