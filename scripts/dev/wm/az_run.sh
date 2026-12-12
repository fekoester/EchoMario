#!/bin/bash
# 2026-12-12: AlphaZero-style teacher. Self-play (oracle3.py, CPU, every worker busy all the time) and the proposal
# network's trainer (az_train.py, GPU) run side by side; workers switch to each new network version at their next
# segment, and every version plays the same held-out eval segments once. Stop: touch runs/smw/az/STOP.
# Report: python3 scripts/dev/wm/az_report.py   Logs: runs/smw/az/selfplay.log, train.log
cd "$(dirname "$0")/../../.." || exit 1
R=${R:-runs/smw/az}  # 2026-12-13: R=runs/smw/az_all ALL=1 = self-play and eval on all 64 levels (memorizing teacher)
mkdir -p $R
if [ -n "$ALL" ]; then SP="--train-part all --eval-part all --eval-segments 64 --eval-every 50"; TS="--split segment"; fi
echo 1000 > /proc/self/oom_score_adj  # first victim for the OOM killer
H=${H:-9}
env -u HSA_OVERRIDE_GFX_VERSION PYTHONPATH=scripts/dev/wm $HOME/venvs/rocm/bin/python -W ignore \
  scripts/dev/wm/az_train.py --root $R $TS --hours $H > $R/train.out 2>&1 &
PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python -W ignore scripts/dev/wm/oracle3.py --root $R $SP --workers ${W:-15} \
  --hours $H > $R/selfplay.out 2>&1
touch $R/STOP
wait
echo "$(date '+%a %H:%M:%S') AZ RUN DONE" >> $R/selfplay.log
