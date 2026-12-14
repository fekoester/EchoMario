#!/bin/bash
# 2026-12-11: models for folds 1-3, so play is measured on 64 held-out levels instead of fold 0's 16. Per fold k:
# recipe A = ospF's (w10, previous button, frame counter, sparse, 3 epochs) -> ospF_f<k>; recipe B = A + 1 epoch
# --rollout 1 (lr 1e-4), like ospFR -> ospFR_f<k>; 2 held-out plays each on fold k (in the background while the next
# fold trains; death_play2.sh waits for memory). Starts after collect_fold0t.sh (its STOPPED line). Each fold is capped
# at 355 random files (~13M transitions, like fold 0's 379 obj_misc files): all ~500 would need 12 GB on the GPU.
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
until grep -q "STOPPED" runs/smw/obj_misc_t_collect.log 2>/dev/null; do sleep 60; done
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
train() {  # tag data extra...
  local T=$1 D=$2; shift 2
  log "training $T on $D"
  PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --data $D --out $M --tag $T --arch sparse --seed 0 --batch 512 \
    --compile --test-files 20 --probe-every 0.5 --probe-plans 8000 --w-move 10 --w-mcont 10 --prev-act --frame-input \
    --max-files 355 \
    "$@" 2>&1 | tee $M/$T.log | tr '\r' '\n' | grep -aE --line-buffered "^   PROBE|train:|saved|Error|Traceback"
  [ -f $M/$T.npz ]
}
for k in 1 2 3; do
  python3 scripts/dev/wm/build_fold.py $k
  train ospF_f$k runs/smw/obj_fold$k --epochs 3 || { log "ospF_f$k failed"; continue; }
  PLAY_EXTRA="--fold $k" DEATHS=runs/smw/obj_f0/deaths_f$k scripts/dev/wm/death_play2.sh $M/ospF_f$k.npz \
    pA_f${k}_1 pA_f${k}_2 > runs/smw/obj_f0/plays_A_f$k.log 2>&1 &
  train ospFR_f$k runs/smw/obj_fold$k --epochs 1 --init $M/ospF_f$k.npz --rollout 1 --lr 1e-4 || { log "ospFR_f$k failed"; continue; }
  wait
  PLAY_EXTRA="--fold $k" DEATHS=runs/smw/obj_f0/deaths_f$k scripts/dev/wm/death_play2.sh $M/ospFR_f$k.npz \
    pB_f${k}_1 pB_f${k}_2 > runs/smw/obj_f0/plays_B_f$k.log 2>&1 &
done
wait
log "CHAIN FOLDS DONE"
