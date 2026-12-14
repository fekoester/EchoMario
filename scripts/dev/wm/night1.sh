#!/bin/bash
# Night, stage 1 (2026-12-06/07): after the on-policy round-2 recording, collect world-model data on mutated
# training levels (CPU, until $1) while round 2 is fine-tuned and tested (GPU); round 3 is skipped (variety first).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/wm_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for the round-2 recording ..."
until [ -f runs/smw/wm_f0/op2/play.json ]; do sleep 20; done
log "mutated-level collection until $1 (14 workers, log runs/smw/wm_collect_mut.log)"
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part train --mutate --out runs/smw/wm_f0/mut \
  --workers 14 --until "$1" > runs/smw/wm_collect_mut.log 2>&1 &
mut=$!
if [ ! -f $M/wm_op2.npz ]; then
  log "round 2: fine-tuning wm_op1 on world-model data + op1 + op2 ..."
  $GPU scripts/smw_wm_train.py --data runs/smw/wm_f0 --extra runs/smw/wm_f0/op1 runs/smw/wm_f0/op2 \
    --init $M/wm_op1.npz --out $M --tag wm_op2 --epochs 5 --lr 1.5e-4 > $M/wm_op2.log 2>&1
fi
tr '\r' '\n' < $M/wm_op2.log | grep -aE "^   test:" | tail -1 | cut -c1-260
for cfg in "std" "nocem --cem 0 --mutations 0"; do
  set -- $cfg
  tag=$1; shift
  $GPU scripts/smw_wm_play.py $M/wm_op2.npz --workers 8 --tag $tag "$@" > $M/wm_op2_play_$tag.log 2>&1
  echo "wm_op2 $tag: $(grep -aE '^(test|train):' $M/wm_op2_play_$tag.log | tr '\n' ' ')"
done
log "waiting for the mutated-level collection ..."
wait $mut
tail -2 runs/smw/wm_collect_mut.log
log "NIGHT1 DONE"
