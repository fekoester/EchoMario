#!/bin/bash
# Full model with the frame counter as input (2026-12-10 morning): all recordings with the extra RAM fields
# (runs/smw/obj_misc, ~11.5M transitions), w10 + previous button + --frame-input, 3 epochs; then drift on the new
# held-out recordings next to ospB (trained on obj_f0 without the frame counter: different data, so only a first look;
# the clean test is misc_sweep.sh, frame counter -15% drift @30 on two seeds).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
T=${1:-ospF}
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "training $T: obj_misc data, w10, previous button, frame counter, 3 epochs"
t0=$(date +%s)
$GPU scripts/smw_obj_train.py --data runs/smw/obj_misc --out $M --tag $T --arch sparse --seed 0 --epochs 3 \
  --batch 512 --compile --test-files 20 --probe-every 0.5 --probe-plans 8000 --w-move 10 --w-mcont 10 --prev-act \
  --frame-input "${@:2}" 2>&1 | tee $M/$T.log
[ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
log "$T trained in $(( ($(date +%s) - t0) / 60 )) min"
$GPU scripts/dev/wm/arch_diag.py $M/ospB.npz $M/$T.npz --data runs/smw/obj_misc/test --files 40 --misc 2>&1 | \
  grep -v Warning | tee runs/smw/obj_f0/arch_diag_$T.log
log "FRAME TRAIN DONE"
