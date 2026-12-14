#!/bin/bash
# 2026-12-11 night: two recipes on all 4 folds (64 held-out levels), against recipe A (ospF's: chain_folds.sh):
#   C = A + --hist 8 (each sprite slot's and Mario's last 8 decisions as input)    -> ospFh_f<k>, plays pC_f<k>_1/2
#   D = A + up/down branch plans (obj_updown, levels not in fold k) replacing part of the data, same frame budget
#                                                                                   -> ospFu_f<k>, plays pD_f<k>_1/2
# No rollout fine-tuning (it played worse: B - A = -0.040). Fold 0 trains on obj_misc like ospF; folds 1-3 on
# obj_fold<k> (A: --max-files 355). One training at a time on the GPU (8.6 GB data + ~2 GB activations each); the
# held-out plays of a model run in the background (CPU emulators + GPU planner) while the next model trains.
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
train() {  # tag data extra...
  local T=$1 D=$2; shift 2
  [ -f $M/$T.npz ] && { log "$T exists"; return 0; }
  log "training $T on $D $*"
  PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --data $D --out $M --tag $T --arch sparse --seed 0 --batch 512 \
    --compile --test-files 20 --probe-every 0.5 --probe-plans 8000 --w-move 10 --w-mcont 10 --prev-act --frame-input \
    --epochs 3 "$@" 2>&1 | tee $M/$T.log | tr '\r' '\n' | grep -aE --line-buffered "^   PROBE|train:|saved|Error|Traceback"
  [ -f $M/$T.npz ]
}
play() {  # model fold tag1 tag2 (skipped when both plays exist: restarts after a stop)
  [ -f $M/$1.$3.play.json ] && [ -f $M/$1.$4.play.json ] && { log "plays of $1 exist"; return 0; }
  PLAY_EXTRA="--fold $2" DEATHS=runs/smw/obj_f0/deaths_f$2 scripts/dev/wm/death_play2.sh $M/$1.npz $3 $4 \
    > runs/smw/obj_f0/plays_$3.log 2>&1 &
}
for k in 0 1 2 3; do
  if [ $k = 0 ]; then D=runs/smw/obj_misc; CAP=""; else D=runs/smw/obj_fold$k; CAP="--max-files 355"; fi
  [ $k = 0 ] || python3 scripts/dev/wm/build_fold.py $k
  train ospFh_f$k $D $CAP --hist 8 && play ospFh_f$k $k pC_f${k}_1 pC_f${k}_2
  F=$(python3 scripts/dev/wm/build_updown_fold.py $k)
  train ospFu_f$k $D --extra runs/smw/obj_updown_f$k --max-frames $F && play ospFu_f$k $k pD_f${k}_1 pD_f${k}_2
done
wait
log "CHAIN CD DONE"
