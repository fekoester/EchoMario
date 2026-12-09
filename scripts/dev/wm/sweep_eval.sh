#!/bin/bash
# Uniform evaluation of sweep models (all with the current rollout code): drift (arch_diag.py, 30 held-out files) and
# the planner check (planner_check.py). Usage: scripts/dev/wm/sweep_eval.sh DIR tag1 tag2 ...
cd "$(dirname "$0")/../../.." || exit 1
D=$1; shift
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
W=""; for t in "$@"; do W="$W $D/$t.npz"; done
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/arch_diag.py $W --files 30 2>&1 | grep -v Warning
for t in "$@"; do
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/planner_check.py $D/$t.npz 2>&1 | grep -a "plans |"
done
echo "SWEEP EVAL DONE"
