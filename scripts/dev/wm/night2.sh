#!/bin/bash
# Night of 2026-12-06/07, one GPU queue (jobs side by side ran out of GPU memory and slowed each other) plus the
# CPU collection on mutated training levels in the background:
#   1. after the on-policy round-2 recording: mutated-level collection until $1 (14 workers)
#   2. round 2: fine-tune wm_op1 on world-model data + op1 + op2; play tests
#   3. variants from scratch on the same data, 6 epochs: base, spatial, reg (dropout 0.1, wd 0.05), spatial+reg
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/wm_f0/models
V=runs/smw/wm_f0/variants
mkdir -p $V
DATA="--data runs/smw/wm_f0 --extra runs/smw/wm_f0/op1 runs/smw/wm_f0/op2"
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for the round-2 recording ..."
until [ -f runs/smw/wm_f0/op2/play.json ]; do sleep 20; done
log "mutated-level collection until $1 (14 workers, log runs/smw/wm_collect_mut.log)"
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part train --mutate --out runs/smw/wm_f0/mut \
  --workers 14 --until "$1" > runs/smw/wm_collect_mut.log 2>&1 &
if [ ! -f $M/wm_op2.npz ]; then
  log "round 2: fine-tuning wm_op1 ..."
  $GPU scripts/smw_wm_train.py $DATA --init $M/wm_op1.npz --out $M --tag wm_op2 --epochs 5 --lr 1.5e-4 > $M/wm_op2.log 2>&1
fi
echo "wm_op2 $(tr '\r' '\n' < $M/wm_op2.log | grep -aE '^   test:' | tail -1 | cut -c1-250)"
for cfg in "std" "nocem --cem 0 --mutations 0"; do
  set -- $cfg
  tag=$1; shift
  $GPU scripts/smw_wm_play.py $M/wm_op2.npz --workers 6 --tag $tag "$@" > $M/wm_op2_play_$tag.log 2>&1
  echo "wm_op2 $tag: $(grep -aE '^(test|train):' $M/wm_op2_play_$tag.log | tr '\n' ' ')"
done
for cfg in "base" "spatial --spatial" "reg --dropout 0.1 --wd 0.05" "spreg --spatial --dropout 0.1 --wd 0.05"; do
  set -- $cfg
  tag=$1; shift
  if [ ! -f $V/$tag.npz ]; then
    log "variant $tag: $*"
    $GPU scripts/smw_wm_train.py $DATA --out $V --tag $tag --epochs 6 "$@" > $V/$tag.log 2>&1
  fi
  echo "$tag $(tr '\r' '\n' < $V/$tag.log | grep -aE '^   test:' | tail -1 | cut -c1-250)"
done
log "NIGHT2 GPU QUEUE DONE"
wait
log "NIGHT2 DONE (collection: $(tail -1 runs/smw/wm_collect_mut.log | cut -c1-120))"
