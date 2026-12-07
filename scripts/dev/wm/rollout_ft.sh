#!/bin/bash
# Imagined-rollout fine-tuning of the object world model (2026-12-07). owm1 drifts when it imagines 30 decisions from
# its own predictions (held-out Brier@30 0.281 vs one-step-accurate); R = owm1 fine-tuned 1 epoch with one rollout
# batch per normal batch (--rollout 1), C = control with the same number of updates but no rollouts (2 epochs).
# Each is scored on all held-out levels (--eval), then R plays the held-out levels after owm1's play test is done.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
COMMON="--data runs/smw/obj_f0 --out $M --init $M/owm1.npz --lr 1e-4 --batch 512 --max-frames 6000000"
for cfg in "owm1_R --rollout 1 --epochs 1" "owm1_C --rollout 0 --epochs 2"; do
  set -- $cfg
  tag=$1; shift
  log "training $tag $*"
  $GPU scripts/smw_obj_train.py $COMMON --tag $tag "$@" 2>&1 | tee $M/$tag.log | tr '\r' '\n' | \
    grep --line-buffered -aE "^   |transitions|saved|Error|Traceback"
  $GPU scripts/smw_obj_train.py --eval $M/$tag.npz --test-plans 10000000 2>&1 | tee $M/${tag}_eval.log | grep -aE "^   test"
done
log "owm1 (all held-out): $(grep -a '^   test' $M/owm1_eval.log)"
log "waiting for owm1's play test ..."
until ! pgrep -f "[s]mw_wm_play.py" > /dev/null; do sleep 30; done
$GPU scripts/smw_wm_play.py $M/owm1_R.npz --obj --workers 8 --plans 128 --cem 0 --mutations 8 --parts test \
  --tag rollout > runs/smw/obj_f0/owm1_R_play.log 2>&1
log "owm1_R play: $(grep -aE '^test:' runs/smw/obj_f0/owm1_R_play.log)"
log "ROLLOUT FT DONE"
