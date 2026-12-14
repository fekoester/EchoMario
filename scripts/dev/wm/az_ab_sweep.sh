#!/bin/bash
# A/B test of the world model's training data (2026-12-13): the AZ teacher's search candidates vs random plans along
# the same teacher paths (az_wm_collect.py), on top of the quick-run base (100 obj_misc files, 1 epoch, as
# base_sweep.sh). Three arms x 2 seeds, all with the 19-button input:
#   C = base only, R = base + random arm, T = base + teacher arm.
# Judged on the held-out levels (fold 0): the trainer's test probe (dead@8 / dead@30 AUC and Brier, picked plan dies)
# and the death audit on ospF's death spots (death_model.py: is the danger seen 4 / 6 / 8 decisions before?).
#   scripts/dev/wm/az_ab_sweep.sh   (waits for runs/smw/az_wm/collect.log to say AZ WM COLLECT DONE)
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
O=runs/smw/az_wm/sweep
mkdir -p $O
log() { echo "$(date '+%a %H:%M:%S') $*"; }
until grep -q 'AZ WM COLLECT DONE' runs/smw/az_wm/collect.log; do sleep 60; done
log "data: random $(ls runs/smw/az_wm/random/train | wc -l) files, teacher $(ls runs/smw/az_wm/teacher/train | wc -l) files"
run() {
  local T=$1; shift
  [ -f $O/$T.npz ] && { log "$T exists"; return; }
  log "$T: $*"
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_misc --out $O --tag $T --arch sparse --epochs 1 \
    --max-files 100 --test-files 40 --test-plans 4000 --batch 512 --compile --log-every 500 \
    --w-move 10 --w-mcont 10 --prev-act --misc-data --frame-input --n-act 19 "$@" > $O/$T.log 2>&1 \
    || log "$T FAILED: $(grep -a Error $O/$T.log | tail -1)"
  grep -a "^train:\|   test:" $O/$T.log | cut -c1-400 | sed "s/^/  $T /"
}
for s in 0 1; do
  run C_s$s --seed $s
  run R_s$s --seed $s --extra runs/smw/az_wm/random/train
  run T_s$s --seed $s --extra runs/smw/az_wm/teacher/train
done
for T in C_s0 C_s1 R_s0 R_s1 T_s0 T_s1; do
  [ -f $O/$T.npz ] || continue
  log "death audit $T"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/death_model.py $O/$T.npz runs/smw/obj_f0/deaths 2>&1 | \
    grep -aE "^ +(12|10|8|6|4|3|2|1) |before"
done
log "summary (held-out test probe)"
for T in C_s0 C_s1 R_s0 R_s1 T_s0 T_s1; do
  grep -a "   test:" $O/$T.log | tail -1 | sed "s/^ */$T /"
done
log "AZ AB SWEEP DONE"
