#!/bin/bash
# Expert iteration, round 2: add the labels of the PPO student + lookahead (iter 41, smw_expert_iter.py with
# ppo_u2708) and train r4ei2 on teacher + DAgger + A* starts + iter 40 + iter 41, 18 epochs; test it alone and
# with the best lookahead. Compare with r4ei (without iter 41).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
PY=".venv/bin/python -W ignore"
log() { echo "$(date '+%a %H:%M') $*"; }
log "waiting for the expert-iteration collection (iter 41) and r4ei ..."
until grep -q '^STOPPED' runs/smw/expert_f0_ppo.log 2>/dev/null && [ -f runs/smw/expert_f0/models/r4ei_fold0.npz ]; do sleep 60; done
log "expert-iteration data: $(ls runs/smw/expert_f0/data | wc -l) episodes; training r4ei2 ..."
mkdir -p runs/smw/expert_f0/models
[ -f runs/smw/expert_f0/models/r4ei2_fold0.npz ] || env -u HSA_OVERRIDE_GFX_VERSION ~/venvs/rocm/bin/python -W ignore \
  scripts/smw_transformer_train.py --data runs/smw/astar_v4_dev/data runs/smw/dagger_tf_f0/data \
  runs/smw/astar_starts/data runs/smw/expert_f0/data --iters 0,1,2,3,4,11,12,13,14,30,40,41 --fold 0 \
  --out runs/smw/expert_f0/models --tag r4ei2 --epochs 18 2>&1 | tee runs/smw/expert_f0/models/r4ei2.log
[ -f runs/smw/expert_f0/models/r4ei2_fold0.npz ] || { log "training failed"; exit 1; }
$PY scripts/smw_transformer_eval.py runs/smw/expert_f0/models/r4ei2_fold0.npz --fold 0 --workers 14
$PY scripts/smw_lookahead.py runs/smw/expert_f0/models/r4ei2_fold0.npz --k 10 --horizon 120 --select stuck --stuck 15 \
  --out runs/smw/lookahead --workers 14 --tag r4ei2_k10_h120_stuck15
log "EI2 DONE"
