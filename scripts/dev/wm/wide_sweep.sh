#!/bin/bash
# Wide terrain test (2026-12-10): w10 + previous button + --wide-terrain, quick runs (100 files, 1 epoch, seeds 0 / 1),
# vs prev / prev_s1 from input_sweep.sh; evaluation of all four with the wide maps (arch_diag --wide) and without.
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
    --w-move 10 --w-mcont 10 --prev-act "$@" > $O/$T.log 2>&1 || log "$T FAILED: $(grep -a Error $O/$T.log | tail -1)"
}
run wide --seed 0 --wide-terrain
run wide_s1 --seed 1 --wide-terrain
for W in "" "--wide"; do
  log "drift ${W:-narrow maps}"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/arch_diag.py $O/prev.npz $O/wide.npz $O/prev_s1.npz \
    $O/wide_s1.npz --files 30 $W 2>&1 | grep -aE "one step|mv_|dead_|k= ?(4|8|16|30) (mario |mario_med|mario_p90|spr |lost)"
done
log "WIDE SWEEP DONE"
