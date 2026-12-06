#!/bin/bash
# The fast trainer with runs of 16 decisions fits less in 18 epochs than fully random batches (val quality 0.775
# vs 0.815; play the same). Try shorter runs (chunk 4, 18 epochs) and more epochs (chunk 16, 36 epochs); test each
# alone. Reference r4ei2 (old trainer): val 0.815, held-out 0.184, training 0.335.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
log() { echo "$(date '+%a %H:%M:%S') $*"; }
D="runs/smw/astar_v4_dev/data runs/smw/dagger_tf_f0/data runs/smw/astar_starts/data runs/smw/expert_f0/data"
for cfg in "c4 4 18" "c16e36 16 36"; do
  set -- $cfg
  log "training r4ei2$1 (chunk $2, $3 epochs) ..."
  env -u HSA_OVERRIDE_GFX_VERSION ~/venvs/rocm/bin/python -W ignore scripts/smw_transformer_train.py --data $D \
    --iters 0,1,2,3,4,11,12,13,14,30,40,41 --fold 0 --out runs/smw/expert_f0/models --tag r4ei2$1 --chunk $2 \
    --epochs $3 2>&1 | tee runs/smw/expert_f0/models/r4ei2$1.log
  .venv/bin/python -W ignore scripts/smw_transformer_eval.py runs/smw/expert_f0/models/r4ei2$1_fold0.npz --fold 0 --workers 15
done
log "CHUNK SWEEP DONE"
