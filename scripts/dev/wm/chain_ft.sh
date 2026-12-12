#!/bin/bash
# 2026-12-12: test of a cheaper protocol for recipe experiments: fine-tune 1 epoch (lr 1e-4) from the fold's recipe-A
# model instead of training 3 epochs from scratch. Per fold k: T = A + 1 epoch on A's own data (the shared control,
# -> ospFT_f<k>, plays pT_f<k>_1/2); U = A + 1 epoch on D's data (A's files + the up/down plans of the levels outside
# fold k at A's frame budget, -> ospFTu_f<k>, plays pU_f<k>_1/2). The protocol is valid if U - T agrees with D - A
# from scratch (-0.027, se 0.018); B (= A + 1 epoch --rollout 1 at lr 1e-4) - T separates the rollout effect from
# the extra epoch. Compare: python3 scripts/dev/wm/fold_compare.py --recipes T,U,B --ref T
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
memgate() {  # loading a fold peaks at ~10 GB of host memory: wait until 14 GB are available
  until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 14 ]; do sleep 60; done
}
train() {  # tag data extra...
  local T=$1 D=$2; shift 2
  [ -f $M/$T.npz ] && { log "$T exists"; return 0; }
  memgate
  log "training $T on $D $*"
  PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --data $D --out $M --tag $T --arch sparse --seed 0 --batch 512 \
    --compile --test-files 20 --probe-every 0.5 --probe-plans 8000 --w-move 10 --w-mcont 10 --prev-act --frame-input \
    --epochs 1 --lr 1e-4 "$@" 2>&1 | tee $M/$T.log | tr '\r' '\n' | grep -aE --line-buffered "^   PROBE|train:|saved|Error|Traceback"
  [ -f $M/$T.npz ]
}
play() {  # model fold tag1 tag2 (skipped when both plays exist)
  [ -f $M/$1.$3.play.json ] && [ -f $M/$1.$4.play.json ] && { log "plays of $1 exist"; return 0; }
  PLAY_EXTRA="--fold $2" DEATHS=runs/smw/obj_f0/deaths_f$2 scripts/dev/wm/death_play2.sh $M/$1.npz $3 $4 \
    > runs/smw/obj_f0/plays_$3.log 2>&1 &
}
for k in 0 1 2 3; do
  if [ $k = 0 ]; then D=runs/smw/obj_misc; CAP=""; A=$M/ospF.npz; else D=runs/smw/obj_fold$k; CAP="--max-files 355"; A=$M/ospF_f$k.npz; fi
  [ $k = 0 ] || python3 scripts/dev/wm/build_fold.py $k
  train ospFT_f$k $D $CAP --init $A && play ospFT_f$k $k pT_f${k}_1 pT_f${k}_2
  F=$(python3 scripts/dev/wm/build_updown_fold.py $k)
  train ospFTu_f$k $D --extra runs/smw/obj_updown_f$k --max-frames $F --init $A && play ospFTu_f$k $k pU_f${k}_1 pU_f${k}_2
done
wait
log "CHAIN FT DONE"
