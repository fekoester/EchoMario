#!/bin/bash
# Why does owm1_R (better held-out Brier) play worse than owm1? Both play the held-out levels again with --audit: every
# chosen plan is also played out in a copy of the real game, so predicted vs real death / ground of the plans the
# planner actually picks can be compared (2026-12-08). Waits for other play tests; the two models run side by side.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for running play tests ..."
until ! pgrep -f "[s]mw_wm_play.py" > /dev/null; do sleep 30; done
PIDS=()
for w in owm1 owm1_R; do
  $GPU scripts/smw_wm_play.py $M/$w.npz --obj --workers 8 --plans 128 --cem 0 --mutations 8 --parts test --audit \
    --tag audit > runs/smw/obj_f0/${w}_audit.log 2>&1 &
  PIDS+=($!)
done
tail -F runs/smw/obj_f0/owm1_audit.log runs/smw/obj_f0/owm1_R_audit.log &
TAIL=$!
wait "${PIDS[@]}"
kill $TAIL
for w in owm1 owm1_R; do log "$w: $(grep -aE '^test:|^chosen' runs/smw/obj_f0/${w}_audit.log | tr '\n' ' ')"; done
.venv/bin/python scripts/dev/wm/audit_report.py $M/owm1.audit.play.json $M/owm1_R.audit.play.json
log "AUDIT DONE"
