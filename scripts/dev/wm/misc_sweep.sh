#!/bin/bash
# Extra RAM fields as input (2026-12-10, sprite_misc_pairs.py: the frame counter and some sprite tables decide part
# of the sprites' movement). On the new recordings only (runs/smw/obj_misc: ~150 train / 52 held-out files): quick
# runs (100 files, 1 epoch, w10 + previous button) without / with --frame-input / with --frame-input --spr-misc, seeds
# 0 and 1, then drift on the new held-out files.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
O=runs/smw/obj_misc/sweep
mkdir -p $O
log() { echo "$(date '+%a %H:%M:%S') $*"; }
run() {
  local T=$1; shift
  log "$T: $*"
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_misc --out $O --tag $T --arch sparse --epochs 1 \
    --max-files 100 --test-files 40 --test-plans 4000 --batch 512 --compile --log-every 500 \
    --w-move 10 --w-mcont 10 --prev-act --misc-data "$@" > $O/$T.log 2>&1 || log "$T FAILED: $(grep -a Error $O/$T.log | tail -1)"
}
for s in 0 1; do
  run base_s$s --seed $s
  run frame_s$s --seed $s --frame-input
  run fmisc_s$s --seed $s --frame-input --spr-misc
done
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/arch_diag.py $O/base_s0.npz $O/frame_s0.npz $O/fmisc_s0.npz \
  $O/base_s1.npz $O/frame_s1.npz $O/fmisc_s1.npz --data runs/smw/obj_misc/test --files 40 --misc 2>&1 | \
  grep -aE "test files|one step|mv_|sp_|spawn|despawn|dead_|k= ?(1|4|8|16|30) (mario |mario_med|mario_p90|spr |spr_med|lost|extra)"
log "MISC SWEEP DONE"
