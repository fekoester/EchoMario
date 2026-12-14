#!/bin/bash
# Series 4 (fold 0): PPO checkpoint u2050 (07:30) alone and with the best lookahead (all buttons, 4 s, stuck 0.5 s).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
P=runs/smw/ppo_f0/ppo_u2050_fold0.npz
[ -f runs/smw/ppo_f0/ppo_u2050_fold0.closed.json ] || .venv/bin/python -W ignore scripts/smw_transformer_eval.py $P --fold 0 --workers 6
[ -f runs/smw/lookahead/ppo_u2050_k10_h120_stuck15.summary.json ] || .venv/bin/python -W ignore scripts/smw_lookahead.py $P \
  --workers 6 --k 10 --horizon 120 --select stuck --stuck 15 --tag ppo_u2050_k10_h120_stuck15
echo "SERIES4 DONE"
