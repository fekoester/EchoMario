#!/bin/bash
# 2026-12-12: gate for online adaptation (docs/world_model.md "Online adaptation"). How much is it worth to have
# seen the held-out levels' objects? L = the fold's A model + 1 epoch (lr 1e-4) on A's own data PLUS the teacher
# recordings of the fold's 16 held-out levels (<data>/test) -> ospFL_f<k>, plays pL_f<k>_1/2. Control = T (chain_ft.sh:
# the identical fine-tune without those recordings, plays exist for folds 0 and 1). L - T is the ceiling of what
# learning inside the held-out levels can give: if it is small, online adaptation is not worth building.
# Compare: python3 scripts/dev/wm/fold_compare.py --recipes L,T,A --ref T
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
memgate() { until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 14 ]; do sleep 60; done; }
train() {  # tag data extra...
  local T=$1 D=$2; shift 2
  [ -f $M/$T.npz ] && { log "$T exists"; return 0; }
  memgate
  log "training $T on $D $*"
  PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --data $D --out $M --tag $T --arch sparse --seed 0 --batch 512 \
    --compile --test-files 20 --probe-every 0.5 --probe-plans 8000 --w-move 10 --w-mcont 10 --prev-act --frame-input \
    --epochs 1 --lr 1e-4 "$@" 2>&1 | tee $M/$T.log | tr '\r' '\n' | grep -aE --line-buffered "^   PROBE|extra data|train:|saved|Error|Traceback"
  [ -f $M/$T.npz ]
}
play() {  # model fold tag1 tag2
  [ -f $M/$1.$3.play.json ] && [ -f $M/$1.$4.play.json ] && { log "plays of $1 exist"; return 0; }
  PLAY_EXTRA="--fold $2" DEATHS=runs/smw/obj_f0/deaths_f$2 scripts/dev/wm/death_play2.sh $M/$1.npz $3 $4 \
    > runs/smw/obj_f0/plays_$3.log 2>&1 &
}
for k in ${FOLDS:-0 1}; do
  if [ $k = 0 ]; then D=runs/smw/obj_misc; CAP=""; A=$M/ospF.npz; else D=runs/smw/obj_fold$k; CAP="--max-files 355"; A=$M/ospF_f$k.npz; fi
  train ospFL_f$k $D $CAP --extra $D/test --init $A && play ospFL_f$k $k pL_f${k}_1 pL_f${k}_2
done
wait
log "CHAIN CEILING DONE"
