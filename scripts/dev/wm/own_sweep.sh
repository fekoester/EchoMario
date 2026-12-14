#!/bin/bash
# Sprite head as corrections to "keeps its speed" (--own-motion, 2026-12-10; sprite_onestep.py: the plain head was no
# better than that baseline). Quick runs as misc_sweep.sh (obj_misc, 100 files, 1 epoch, w10, previous button, frame
# counter), seeds 0 and 1, with and without; then one-step sprite errors, frozen-field rollouts and drift.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
O=runs/smw/obj_misc/sweep
log() { echo "$(date '+%a %H:%M:%S') $*"; }
run() {
  local T=$1; shift
  [ -f $O/$T.npz ] && { log "$T exists"; return; }
  log "$T: $*"
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_misc --out $O --tag $T --arch sparse --epochs 1 \
    --max-files 100 --test-files 40 --test-plans 4000 --batch 512 --compile --log-every 500 \
    --w-move 10 --w-mcont 10 --prev-act --misc-data --frame-input "$@" > $O/$T.log 2>&1 || log "$T FAILED: $(grep -a Error $O/$T.log | tail -1)"
}
for s in 0 1; do
  run frame_s$s --seed $s
  run own_s$s --seed $s --own-motion
done
for T in frame_s0 own_s0 frame_s1 own_s1; do
  log "one step $T"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/sprite_onestep.py $O/$T.npz --data runs/smw/obj_misc/test --misc \
    2>&1 | grep -aE "sprite steps|^  all|8 normal|near Mario|off screen|speed error|own one-step|type 0x(65|63|64|3D|AF)"
done
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/arch_diag.py $O/frame_s0.npz $O/own_s0.npz $O/frame_s1.npz \
  $O/own_s1.npz --data runs/smw/obj_misc/test --files 40 --misc 2>&1 | \
  grep -aE "test files|one step|mv_|sp_|dead_|k= ?(1|4|8|16|30) (mario |mario_med|mario_p90|spr |spr_med|lost|extra)"
log "OWN SWEEP DONE"
