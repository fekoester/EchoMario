#!/bin/bash
# Follow-up of loss_sweep.sh (2026-12-09): w10 (Mario movement / continuous state x10) won; test w10 + beta, and w10 /
# base with another seed (other data subset) for the noise level. Then the uniform evaluation of all of them.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
O=runs/smw/obj_f0/sweep
log() { echo "$(date '+%a %H:%M:%S') $*"; }
run() {
  local T=$1; shift
  log "$T: $*"
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $O --tag $T --arch sparse --epochs 1 \
    --max-files 100 --test-files 40 --test-plans 4000 --batch 512 --compile --log-every 500 "$@" > $O/$T.log 2>&1
}
run w10b --seed 0 --w-move 10 --w-mcont 10 --beta 0.0625
run w10_s1 --seed 1 --w-move 10 --w-mcont 10
run base_s1 --seed 1
scripts/dev/wm/sweep_eval.sh $O base w10 w10b base_s1 w10_s1
log "SWEEP2 DONE"
