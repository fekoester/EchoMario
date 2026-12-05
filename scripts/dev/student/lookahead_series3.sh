#!/bin/bash
# Third lookahead series (fold 0, model r4): the 'stuck' selection won series 2 (k10 h120: held-out 0.528).
# Variants: switch to the full search sooner (after 0.5 s without progress), and a 2 s horizon.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
M=runs/smw/dagger_tf_f0/models/r4_fold0.npz
run() { tag=$1; shift; [ -f runs/smw/lookahead/$tag.summary.json ] && return
  .venv/bin/python -W ignore scripts/smw_lookahead.py $M --workers 6 --tag $tag "$@"; }
run r4_k10_h120_stuck15 --k 10 --horizon 120 --select stuck --stuck 15
run r4_k10_h64_stuck --k 10 --horizon 64 --select stuck
P=runs/smw/ppo_f0/ppo_u1200_fold0.npz  # PPO halfway (03:40); the morning script tests the last checkpoint
[ -f runs/smw/ppo_f0/ppo_u1200_fold0.closed.json ] || .venv/bin/python -W ignore scripts/smw_transformer_eval.py $P --fold 0 --workers 6
M=$P run ppo_u1200_k10_h120_stuck --k 10 --horizon 120 --select stuck
echo "SERIES3 DONE"
