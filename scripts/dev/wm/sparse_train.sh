#!/bin/bash
# Sparse object world model (2026-12-08, Felix: "only use important information"): the slot model (owm1..3) makes a
# token of every object slot, but on average only ~3 of the 46 slots hold an object, and the 42 terrain patches go
# through every layer although the terrain never changes. The sparse model (smw_obj_model.py arch 'sparse') keeps only
# Mario, the button, the present objects and 4 spawn tokens; the terrain is a fixed reference every layer looks at.
# Trained like the slot models for a fair comparison, with the same seeds / data subsets:
#   osp2 = owm2's settings (seed 1, 5M frames, 2 epochs), osp1 = owm1's (seed 0, 9M frames, 3 epochs), osp3 = owm3's
# then the full held-out evaluation and the planner's own statistics (planner_check.py) for each, next to the slot
# models.
#   scripts/dev/wm/sparse_train.sh
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
train() {  # tag seed frames epochs
  local T=$1
  log "training $T: sparse, seed $2, $3 frames, $4 epochs"
  ( while sleep 120; pgrep -f "[-]-tag $T" > /dev/null; do
      [ $M/${T}_curve.jsonl -nt $M/${T}_curve.png ] && .venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl > /dev/null 2>&1
    done ) &
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $M --tag $T --arch sparse --seed $2 --epochs $4 \
    --batch 512 --max-frames $3 --probe-every 0.5 --probe-plans 16000 2>&1 | tee $M/$T.log
  [ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
  .venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl
  $GPU scripts/smw_obj_train.py --eval $M/$T.npz --test-plans 10000000 2>&1 | tee $M/${T}_eval.log | grep -aE "^   test"
}
train osp2 1 5000000 2
train osp1 0 9000000 3
train osp3 2 5000000 2
log "held-out, all plans (one step / imagined 30 decisions / plan picking):"
for m in owm1 osp1 owm2 osp2 owm3 osp3; do
  echo "  $m: $(grep -a '^   test' $M/${m}_eval.log | tail -1 | sed 's/^   test: //')"
done
log "planner statistics (ObjPlanner.imagine on 42k recorded held-out plans) and speed:"
for m in owm1 osp1 owm2 osp2 owm3 osp3; do
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/planner_check.py $M/$m.npz 2>&1 | grep -a "plans |"
done
log "SPARSE DONE"
