#!/bin/bash
# Student prior in the world-model planner: wm_op2 (std planner) + r4ei2fast's q for the first button, several weights
# (tiles per unit of q; 1000 = the student's button always, the model only picks the rest of the plan).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/wm_f0/models
S=runs/smw/expert_f0/models/r4ei2fast_fold0.npz
for w in ${@:-2 8 30 1000}; do
  $GPU scripts/smw_wm_play.py $M/wm_op2.npz --workers 6 --student $S --prior $w --tag prior$w > $M/wm_op2_play_prior$w.log 2>&1
  echo "$(date '+%H:%M') prior $w: $(grep -aE '^(test|train):' $M/wm_op2_play_prior$w.log | tr '\n' ' ')"
done
