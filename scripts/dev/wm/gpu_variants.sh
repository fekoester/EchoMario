#!/bin/bash
# World-model variants on the same data (fold-0 world-model data + on-policy round 1), from scratch, 6 epochs:
# what helps the transfer to unseen levels (the 'test:' lines: dead@30, plan dead / gain)?
#   reg:   dropout 0.1, weight decay 0.05
#   small: d 128, 4 layers (less capacity to memorise levels)
#   big:   d 384, 8 layers
# then 3 more seeds of the best-looking setting for an ensemble (seed 0 = the variant itself).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
OUT=runs/smw/wm_f0/variants
mkdir -p $OUT
run() {  # tag, args...
  local tag=$1; shift
  [ -f $OUT/$tag.npz ] && return
  echo "$(date '+%H:%M') $tag: $*"
  $GPU scripts/smw_wm_train.py --data runs/smw/wm_f0 --extra runs/smw/wm_f0/op1 --out $OUT --tag $tag --epochs 6 "$@" \
    > $OUT/$tag.log 2>&1
  tr '\r' '\n' < $OUT/$tag.log | grep -aE "^   test:" | tail -1 | cut -c1-260
}
run base
run reg --dropout 0.1 --wd 0.05
run small --d 128 --layers 4 --heads 4
run big --d 384 --layers 8 --heads 8
echo "$(date '+%H:%M') GPU VARIANTS DONE"
