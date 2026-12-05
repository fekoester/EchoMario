#!/bin/bash
# Morning part of the overnight run (fold 0), after smw_astar_starts.py (--until 09:00) and smw_ppo_finetune.py
# (--until 10:45) have stopped:
#  1. train the transformer on teacher + DAgger (rounds up to 4) + the A* random-start data, 18 epochs; test it
#     alone and with the 4 s lookahead (all 10 buttons, stuck after 0.5 s: the best setting of series 1-3);
#  2. test the PPO checkpoints (last and middle) alone and with the same lookahead.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
PY=".venv/bin/python -W ignore"
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
LA="$PY scripts/smw_lookahead.py --k 10 --horizon 120 --select stuck --stuck 15 --out runs/smw/lookahead"
log() { echo "$(date '+%a %H:%M') $*"; }

log "waiting for the A* random-start collection to stop ..."
until grep -q '^STOPPED' runs/smw/astar_starts.log 2>/dev/null; do sleep 60; done
log "A* data: $(ls runs/smw/astar_starts/data | wc -l) jobs; training r4starts ..."
mkdir -p runs/smw/starts_f0
if [ ! -f runs/smw/starts_f0/r4starts_fold0.npz ]; then
  env -u HSA_OVERRIDE_GFX_VERSION ~/venvs/rocm/bin/python -W ignore scripts/smw_transformer_train.py \
    --data runs/smw/astar_v4_dev/data runs/smw/dagger_tf_f0/data runs/smw/astar_starts/data \
    --iters 0,1,2,3,4,11,12,13,14,30 --fold 0 --out runs/smw/starts_f0 --tag r4starts --epochs 18 \
    > runs/smw/starts_f0/r4starts.log 2>&1 || { log "training failed (runs/smw/starts_f0/r4starts.log)"; }
fi
tail -c 400 runs/smw/starts_f0/r4starts.log | tr '\r' '\n' | tail -2
[ -f runs/smw/starts_f0/r4starts_fold0.closed.json ] || $PY scripts/smw_transformer_eval.py runs/smw/starts_f0/r4starts_fold0.npz --fold 0 --workers 10
[ -f runs/smw/lookahead/starts_k10_h120_stuck15.summary.json ] || $LA runs/smw/starts_f0/r4starts_fold0.npz --workers 10 --tag starts_k10_h120_stuck15
log "waiting for PPO to stop ..."
until grep -q '^STOPPED' runs/smw/ppo_f0.log 2>/dev/null; do sleep 60; done
last=$(ls runs/smw/ppo_f0/ppo_u*_fold0.npz | sed 's/.*ppo_u\([0-9]*\)_.*/\1/' | sort -n | tail -1)

for u in $last; do  # the halfway checkpoint u1200 is tested in lookahead_series3.sh
  f=runs/smw/ppo_f0/ppo_u${u}_fold0.npz
  [ -f "$f" ] || continue
  [ -f "${f%.npz}.closed.json" ] || $PY scripts/smw_transformer_eval.py "$f" --fold 0 --workers 12
  [ -f runs/smw/lookahead/ppo_u${u}_k10_h120_stuck15.summary.json ] || $LA "$f" --workers 12 --tag ppo_u${u}_k10_h120_stuck15
done
log "MORNING DONE"
