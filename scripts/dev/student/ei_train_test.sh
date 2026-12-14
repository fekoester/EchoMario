#!/bin/bash
# Expert iteration, step 2: after smw_expert_iter.py has stopped and the A*-starts model is trained (GPU free),
# train the next student on teacher + DAgger + A* starts + the lookahead player's labels (iter 40), 18 epochs,
# and test it alone and with the best lookahead. Compare with r4starts (same data without iter 40).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
PY=".venv/bin/python -W ignore"
log() { echo "$(date '+%a %H:%M') $*"; }
log "waiting for the expert-iteration collection and the A*-starts training ..."
until grep -q '^STOPPED' runs/smw/expert_f0.log 2>/dev/null && [ -f runs/smw/starts_f0/r4starts_fold0.npz ]; do sleep 60; done
log "expert-iteration data: $(ls runs/smw/expert_f0/data | wc -l) episodes; training r4ei ..."
mkdir -p runs/smw/expert_f0/models
[ -f runs/smw/expert_f0/models/r4ei_fold0.npz ] || env -u HSA_OVERRIDE_GFX_VERSION ~/venvs/rocm/bin/python -W ignore \
  scripts/smw_transformer_train.py --data runs/smw/astar_v4_dev/data runs/smw/dagger_tf_f0/data \
  runs/smw/astar_starts/data runs/smw/expert_f0/data --iters 0,1,2,3,4,11,12,13,14,30,40 --fold 0 \
  --out runs/smw/expert_f0/models --tag r4ei --epochs 18 2>&1 | tee runs/smw/expert_f0/models/r4ei.log
[ -f runs/smw/expert_f0/models/r4ei_fold0.npz ] || { log "training failed"; exit 1; }
$PY scripts/smw_transformer_eval.py runs/smw/expert_f0/models/r4ei_fold0.npz --fold 0 --workers 8
$PY scripts/smw_lookahead.py runs/smw/expert_f0/models/r4ei_fold0.npz --k 10 --horizon 120 --select stuck --stuck 15 \
  --out runs/smw/lookahead --workers 8 --tag r4ei_k10_h120_stuck15
log "EI DONE"
