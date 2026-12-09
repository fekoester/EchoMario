#!/bin/bash
# Same-data test of the frame counter (2026-12-10, Felix): ospF0 = ospF without --frame-input (same recordings
# runs/smw/obj_misc, same seed, file set and settings; --misc-data keeps exactly the files ospF used). Then drift of
# both on the new held-out recordings and audited play tests of both (planner passes the frame counter from RAM).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "training ospF0: obj_misc data, w10, previous button, NO frame counter, 3 epochs"
t0=$(date +%s)
$GPU scripts/smw_obj_train.py --data runs/smw/obj_misc --out $M --tag ospF0 --arch sparse --seed 0 --epochs 3 \
  --batch 512 --compile --test-files 20 --probe-every 0.5 --probe-plans 8000 --w-move 10 --w-mcont 10 --prev-act \
  --misc-data 2>&1 | tee $M/ospF0.log
[ -f $M/ospF0.npz ] || { log "ospF0: no model"; exit 1; }
log "ospF0 trained in $(( ($(date +%s) - t0) / 60 )) min"
$GPU scripts/dev/wm/arch_diag.py $M/ospF0.npz $M/ospF.npz $M/ospB.npz --data runs/smw/obj_misc/test --files 40 --misc 2>&1 | \
  grep -v Warning | tee runs/smw/obj_f0/arch_diag_frame_ctrl.log
log "drift done; play tests"
PLAY_EXTRA="--compile --wide-terrain" scripts/dev/wm/cautious_play.sh "spF_w|$M/ospF.npz|1|27" "spF0_w|$M/ospF0.npz|1|27"
.venv/bin/python scripts/dev/wm/compare_plays.py owm1=owm1.std,owm1.audit,owm1.p3 spB=ospB.spB_w,ospB.spB_w2 \
  spF=ospF.spF_w spF0=ospF0.spF0_w
log "FRAME CTRL DONE"
