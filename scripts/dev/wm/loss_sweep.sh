#!/bin/bash
# Loss-weight sweep against rollout drift (2026-12-09). One step is accurate (~2 px), but imagined rollouts drift ~2
# tiles after 8 decisions; the movement / speed losses are tiny next to the others (a 2 px error costs ~0.002), so the
# model may not care about pixel precision. Quick runs on ~1/5 of the data (100 files, 1 epoch, sparse, compiled),
# each scored by the drift of the final model (Mario / sprites after 8 and 30 decisions) and Brier, on 40 held-out
# files. Baseline = all weights 1.
#   scripts/dev/wm/loss_sweep.sh
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
O=runs/smw/obj_f0/sweep
mkdir -p $O
log() { echo "$(date '+%a %H:%M:%S') $*"; }
run() {  # tag, extra args
  local T=$1; shift
  log "$T: $*"
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $O --tag $T --arch sparse --seed 0 --epochs 1 \
    --max-files 100 --test-files 40 --test-plans 4000 --batch 512 --compile --log-every 500 "$@" > $O/$T.log 2>&1
  echo "  $T: $(grep -a '^   test' $O/$T.log | tail -1 | sed 's/^   test: //')"
}
run base
run w10 --w-move 10 --w-mcont 10
run w10s --w-move 10 --w-mcont 10 --w-spos 10
run beta --beta 0.0625
run w30b --w-move 30 --w-mcont 30 --w-spos 10 --beta 0.0625
log "SWEEP DONE"
