#!/bin/bash
# 2026-12-13: the reservoir imaginator (res_train.py -> resF) played on fold 0's 16 held-out levels exactly like model
# A (ospF): same planner (128 plans, mutations 8, risk 1, gain cap 27, wide terrain), 2 plays of 32 episodes; then the
# offline test line of both models (same held-out recordings) and the play table (R vs A, paired).
# Needs ~8 free CPU threads (run when the AZ self-play is done or stopped).
cd "$(dirname "$0")/../../.." || exit 1
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
log() { echo "$(date '+%a %H:%M:%S') $*"; }
[ -f $M/resF.npz ] || { log "no $M/resF.npz (res_train.py first)"; exit 1; }
for m in resF ospF; do
  [ -f runs/smw/obj_f0/eval_$m.log ] || PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --eval $M/$m.npz \
    --data runs/smw/obj_misc --misc-data --arch sparse 2>&1 | grep -v Warning > runs/smw/obj_f0/eval_$m.log
  log "$m offline: $(grep 'test:' runs/smw/obj_f0/eval_$m.log)"
done
DEATHS=runs/smw/obj_f0/deaths_res scripts/dev/wm/death_play2.sh $M/resF.npz pR_f0_1 pR_f0_2
python3 scripts/dev/wm/fold_compare.py --recipes R,A --ref A
log "RES PLAY DONE"
