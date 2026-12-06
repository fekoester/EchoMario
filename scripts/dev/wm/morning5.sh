#!/bin/bash
# Morning 2026-12-07: the final world model on all data (wm_f0 + op1 + op2 + mutated levels), 3 epochs (5-epoch runs
# were killed by earlyoom in epoch 4: the trainer's host memory grows ~1 GB per epoch from 23 GB), nothing else running;
# then wide play tests alone and with the student prior 15.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
F=runs/smw/wm_f0/final
tag=${1:-wmall3}
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "training $tag (3 epochs)"
$GPU scripts/smw_wm_train.py --data runs/smw/wm_f0 --extra runs/smw/wm_f0/op1 runs/smw/wm_f0/op2 \
  runs/smw/wm_f0/mut/train ${EXTRA_DATA} --out $F --tag $tag --epochs 3 > $F/$tag.log 2>&1
echo "$tag $(tr '\r' '\n' < $F/$tag.log | grep -aE '^   test:' | tail -1 | cut -c1-250)"
[ -f $F/$tag.npz ] || { log "no model"; exit 1; }
WM=$F/$tag.npz scripts/dev/wm/wide_prior.sh 0 15
log "MORNING5 $tag DONE"
