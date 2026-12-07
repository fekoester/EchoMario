#!/bin/bash
# Keep training the object world model on its own imagined rollouts as long as it gets better on the held-out levels
# (2026-12-07, after owm1_R: Brier@30 0.281 -> 0.214 in one epoch). Starts from owm1_R once the control owm1_C of
# rollout_ft.sh is scored; constant lr 5e-5; every quarter epoch a probe scores 16k held-out plans (fixed set), writes
# a row to owm1_R2_curve.jsonl (plot: scripts/dev/wm/plot_curve.py) and keeps the best weights; stops after 4 probes
# (one epoch) without a better Brier@30, at most 8 epochs. Then the best weights get the full held-out evaluation and
# play the held-out levels (after owm1_R's play test).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
T=owm1_R2
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for the control owm1_C to be scored ..."
until grep -qa '^   test' $M/owm1_C_eval.log 2>/dev/null; do sleep 60; done
log "owm1_C (all held-out): $(grep -a '^   test' $M/owm1_C_eval.log)"
log "training $T from owm1_R (probe every 0.25 epoch, patience 4, max 8 epochs)"
# redraw the learning curve (<tag>_curve.png) after every probe while training runs
( while sleep 120; pgrep -f "[-]-tag $T" > /dev/null; do
    [ $M/${T}_curve.jsonl -nt $M/${T}_curve.png ] && .venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl > /dev/null 2>&1
  done ) &
$GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $M --init $M/owm1_R.npz --batch 512 --max-frames 6000000 \
  --rollout 1 --epochs 8 --sched const --lr 5e-5 --probe-every 0.25 --probe-plans 16000 --patience 4 --tag $T 2>&1 | \
  tee $M/$T.log
.venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl
$GPU scripts/smw_obj_train.py --eval $M/${T}_best.npz --test-plans 10000000 2>&1 | tee $M/${T}_best_eval.log | \
  grep -aE "^   test"
log "waiting for owm1_R's play test ..."
until ! pgrep -f "[s]mw_wm_play.py" > /dev/null; do sleep 30; done
$GPU scripts/smw_wm_play.py $M/${T}_best.npz --obj --workers 8 --plans 128 --cem 0 --mutations 8 --parts test \
  --tag rollout > runs/smw/obj_f0/${T}_play.log 2>&1
log "$T play: $(grep -aE '^test:' runs/smw/obj_f0/${T}_play.log)"
log "ROLLOUT MORE DONE"
