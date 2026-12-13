#!/bin/bash
# Equal-steps control for az_ab_sweep.sh (2026-12-13): C2 = base only, 2 epochs, i.e. about as many gradient steps
# as R / T (1 epoch on base + 3.5-3.9M extra transitions). Separates "more data along the teacher's paths" from
# "more training steps". Same recipe, probe and death audit as az_ab_sweep.sh.
#   scripts/dev/wm/az_ab_control.sh
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
O=runs/smw/az_wm/sweep
log() { echo "$(date '+%a %H:%M:%S') $*"; }
for s in 0 1; do
  T=C2_s$s
  [ -f $O/$T.npz ] && { log "$T exists"; continue; }
  log "$T"
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_misc --out $O --tag $T --arch sparse --epochs 2 \
    --max-files 100 --test-files 40 --test-plans 4000 --batch 512 --compile --log-every 500 \
    --w-move 10 --w-mcont 10 --prev-act --misc-data --frame-input --n-act 19 --seed $s > $O/$T.log 2>&1 \
    || log "$T FAILED: $(grep -a Error $O/$T.log | tail -1)"
  grep -a "   test:" $O/$T.log | tail -1 | sed "s/^ */$T /"
  log "death audit $T"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/death_model.py $O/$T.npz runs/smw/obj_f0/deaths 2>&1 | \
    grep -aE "^ +(12|10|8|6|4|3|2|1) |before"
done
log "AZ AB CONTROL DONE"
