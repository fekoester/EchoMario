#!/bin/bash
# Wide test of the student prior in the world-model planner (wm_op2, std planner): 16 start delays (0, 5, .., 75) on
# the held-out levels (256 runs), 2 on the training levels (96). Weights (tiles per unit of q) as arguments; 0 = no
# student.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
W=${WM:-runs/smw/wm_f0/models/wm_op2.npz}
S=runs/smw/expert_f0/models/r4ei2fast_fold0.npz
for w in "$@"; do
  st="--student $S --prior $w"; [ "$w" = 0 ] && st=""
  W0=${W%%,*}
  log=${W0%.npz}_wide_prior$w${TAG}.log
  $GPU scripts/smw_wm_play.py $W --workers ${WORKERS:-6} $st --starts $(seq -s, 0 5 75) --train-starts 0,40 \
    --tag wide_prior$w$TAG $EXTRA > $log 2>&1
  echo "$(date '+%H:%M') $(basename $W0)$([ "$W" != "$W0" ] && echo +ens) wide prior $w$TAG: $(grep -aE '^(test|train):' $log | tr '\n' ' ')"
done
