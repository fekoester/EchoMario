#!/bin/bash
# Check of the faster trainer (shared frames per batch, runs of 16 consecutive decisions, threaded loading,
# cached frame tokens in the CPU policy): retrain r4ei2's data and settings as r4ei2fast and test it alone.
# Compare with r4ei2 (old trainer: held-out 0.184, training 0.335; 75 min training).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "training r4ei2fast ..."
env -u HSA_OVERRIDE_GFX_VERSION ~/venvs/rocm/bin/python -W ignore scripts/smw_transformer_train.py \
  --data runs/smw/astar_v4_dev/data runs/smw/dagger_tf_f0/data runs/smw/astar_starts/data runs/smw/expert_f0/data \
  --iters 0,1,2,3,4,11,12,13,14,30,40,41 --fold 0 --out runs/smw/expert_f0/models --tag r4ei2fast --epochs 18 \
  2>&1 | tee runs/smw/expert_f0/models/r4ei2fast.log
log "testing alone ..."
.venv/bin/python -W ignore scripts/smw_transformer_eval.py runs/smw/expert_f0/models/r4ei2fast_fold0.npz --fold 0 --workers 15
log "FAST CHECK DONE"
