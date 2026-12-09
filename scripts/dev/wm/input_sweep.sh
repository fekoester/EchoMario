#!/bin/bash
# Missing-input test (2026-12-10, input_audit.py): the previous decision's button (a jump needs a fresh B press) and
# the sprite timer values, each added to the w10 setting, in the same quick runs as loss_sweep2.sh (100 files, 1
# epoch, seeds 0 and 1); baselines w10 / w10_s1 from that sweep. Then the uniform evaluation.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
O=runs/smw/obj_f0/sweep
log() { echo "$(date '+%a %H:%M:%S') $*"; }
run() {
  local T=$1; shift
  log "$T: $*"
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $O --tag $T --arch sparse --epochs 1 \
    --max-files 100 --test-files 40 --test-plans 4000 --batch 512 --compile --log-every 500 \
    --w-move 10 --w-mcont 10 "$@" > $O/$T.log 2>&1 || log "$T FAILED: $(grep -a Error $O/$T.log | tail -1)"
}
run prev --seed 0 --prev-act
run prev_s1 --seed 1 --prev-act
run prevtim --seed 0 --prev-act --timer-vals
scripts/dev/wm/sweep_eval.sh $O w10 prev prevtim w10_s1 prev_s1
log "INPUT SWEEP DONE"
