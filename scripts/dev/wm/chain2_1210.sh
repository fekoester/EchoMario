#!/bin/bash
# Night chain, second part (2026-12-10 04:45): the seed-1 runs of the extra-fields sweep failed on a file the running
# collection was still writing (the loader now skips such files). Redo them and the evaluation, then ospB2 (all
# data, w10, previous button, seed 1) and the 3-model ensemble play. Memory guard before every step.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
O=runs/smw/obj_misc/sweep
log() { echo "$(date '+%a %H:%M:%S') $*"; }
mem_ok() { while [ "$(free -m | awk '/Mem/{print $7}')" -lt 10000 ]; do log "waiting for memory"; sleep 60; done; }
run() {
  local T=$1; shift
  log "$T: $*"; mem_ok
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_misc --out $O --tag $T --arch sparse --epochs 1 \
    --max-files 100 --test-files 40 --test-plans 4000 --batch 512 --compile --log-every 500 \
    --w-move 10 --w-mcont 10 --prev-act --misc-data "$@" > $O/$T.log 2>&1 || log "$T FAILED: $(grep -a Error $O/$T.log | tail -1)"
}
run frame_s1 --seed 1 --frame-input
run fmisc_s1 --seed 1 --frame-input --spr-misc
log "drift on the new held-out recordings"
$GPU scripts/dev/wm/arch_diag.py $O/base_s0.npz $O/frame_s0.npz $O/fmisc_s0.npz $O/base_s1.npz $O/frame_s1.npz \
  $O/fmisc_s1.npz --data runs/smw/obj_misc/test --files 40 --misc 2>&1 | grep -v Warning
log "MISC SWEEP DONE"; mem_ok
SEED=1 scripts/dev/wm/alldata_train.sh ospB2 --w-move 10 --w-mcont 10 --prev-act > runs/smw/obj_f0/alldata_train_ospB2.log 2>&1
log "ospB2 done"; mem_ok
[ -f $M/ospB2.npz ] && PLAY_EXTRA="--compile --wide-terrain" scripts/dev/wm/cautious_play.sh \
  "spABB2_w|$M/ospB.npz,$M/ospA.npz,$M/ospB2.npz|1|27" > runs/smw/obj_f0/play_ens_1210.log 2>&1
log "CHAIN DONE"
