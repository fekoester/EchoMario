#!/bin/bash
# Property-byte sprite embedding (--prop-embed, Felix 2026-12-10: shared base per kind of sprite + small per-type
# corrections) vs the unknown-type token (otype_s*) and baselines (fb_s*), same files and evaluation.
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
run pk_s0 --seed 0 --own-motion --type-drop 0.1 --prop-embed
run pk_s1 --seed 1 --own-motion --type-drop 0.1 --prop-embed
for T in fb_s0 otype_s0 pk_s0 fb_s1 otype_s1 pk_s1; do
  grep -a "sprite types:\|   test:" $O/$T.log | sed "s/^/  $T /"
  log "one step $T"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/sprite_onestep.py $O/$T.npz --data runs/smw/obj_misc/test --misc \
    2>&1 | grep -aE "sprite steps|^  all|8 normal|unseen|rare|common|near Mario|off screen|speed error|own one-step|type 0x(65|63|64|3D|AF|BF)"
done
for T in pk_s0 pk_s1; do
  log "death audit $T"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/death_model.py $O/$T.npz runs/smw/obj_f0/deaths 2>&1 | \
    grep -aE "^ +(12|10|8|6|4|3|2|1) |before"
done
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/arch_diag.py $O/fb_s0.npz $O/otype_s0.npz $O/pk_s0.npz \
  $O/fb_s1.npz $O/otype_s1.npz $O/pk_s1.npz --data runs/smw/obj_misc/test --files 40 --misc 2>&1 | \
  grep -aE "test files|one step|mv_|sp_|dead_|k= ?(1|4|8|16|30) (mario |mario_med|spr |spr_med|lost|extra)"
log "PROP SWEEP DONE"
