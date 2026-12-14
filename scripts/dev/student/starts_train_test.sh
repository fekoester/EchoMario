#!/bin/bash
# Step 1 of morning.sh again (the first try ran out of GPU memory while PPO shared the GPU; fixed in the trainer).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
PY=".venv/bin/python -W ignore"
env -u HSA_OVERRIDE_GFX_VERSION ~/venvs/rocm/bin/python -W ignore scripts/smw_transformer_train.py \
  --data runs/smw/astar_v4_dev/data runs/smw/dagger_tf_f0/data runs/smw/astar_starts/data \
  --iters 0,1,2,3,4,11,12,13,14,30 --fold 0 --out runs/smw/starts_f0 --tag r4starts --epochs 18 \
  2>&1 | tee runs/smw/starts_f0/r4starts.log || exit 1
[ -f runs/smw/starts_f0/r4starts_fold0.npz ] || exit 1
$PY scripts/smw_transformer_eval.py runs/smw/starts_f0/r4starts_fold0.npz --fold 0 --workers 10
$PY scripts/smw_lookahead.py runs/smw/starts_f0/r4starts_fold0.npz --k 10 --horizon 120 --select stuck --stuck 15 \
  --out runs/smw/lookahead --workers 10 --tag starts_k10_h120_stuck15
echo "STARTS DONE"
