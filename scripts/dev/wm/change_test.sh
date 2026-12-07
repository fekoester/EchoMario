#!/bin/bash
# Felix's idea (2026-12-07): train the frame prediction on what changes. Three models on all data (3 epochs each, one
# at a time): A baseline, B changed cells (after shifting the old frame by the view's move) weighted 1 + 30,
# C as B + the decoder starts from the shifted old frame. Then wide play tests (alone, student prior 15) of A and of
# the variant with the best held-out Brier@8.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
F=runs/smw/wm_f0/change
mkdir -p $F
DATA="--data runs/smw/wm_f0 --extra runs/smw/wm_f0/op1 runs/smw/wm_f0/op2 runs/smw/wm_f0/mut/train runs/smw/wm_f0/opm"
log() { echo "$(date '+%a %H:%M:%S') $*"; }
for cfg in "A" "B --change-w 30" "C --change-w 30 --align-base"; do
  set -- $cfg
  tag=$1; shift
  if [ ! -f $F/$tag.npz ]; then
    log "training $tag $*"
    $GPU scripts/smw_wm_train.py $DATA --out $F --tag $tag --epochs 3 "$@" 2>&1 | tee $F/$tag.log | \
      tr '\r' '\n' | grep --line-buffered -aE "^   (val|test):|branch points|Error|Traceback"
  fi
  echo "$tag $(tr '\r' '\n' < $F/$tag.log | grep -aE '^   test:' | tail -1)"
done
best=$(for t in B C; do echo "$(tr '\r' '\n' < $F/$t.log | grep -aE '^   test:' | tail -1 | grep -o 'dead@8 [0-9.]* (brier [0-9.]*' | grep -o '[0-9.]*$') $t"; done | sort -n | head -1 | cut -d' ' -f2)
log "best change variant by test Brier@8: $best"
for t in A $best; do WM=$F/$t.npz scripts/dev/wm/wide_prior.sh 0 15; done
log "CHANGE TEST DONE"
