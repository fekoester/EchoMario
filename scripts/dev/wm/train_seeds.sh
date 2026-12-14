#!/bin/bash
# Independent object world models for the cautious planner's ensemble (2026-12-08). The first ensemble (owm1 + its
# fine-tunes R, P, C) disagrees too little to be a useful risk signal. owm2 and owm3 are trained from scratch with
# other seeds: other initial weights and another random 5M-frame subset of the training files (bagging), 2 epochs
# (held-out scores level off after ~2), probes every half epoch. Then all are scored offline as an ensemble
# (cautious_check.py) and the best ensemble setting plays the held-out levels with the audit, after the plays of
# cautious_play.sh.
#   scripts/dev/wm/train_seeds.sh
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
for s in 2 3; do
  T=owm$s
  log "training $T from scratch (seed $((s - 1)), 5M frames, 2 epochs)"
  ( while sleep 120; pgrep -f "[-]-tag $T" > /dev/null; do
      [ $M/${T}_curve.jsonl -nt $M/${T}_curve.png ] && .venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl > /dev/null 2>&1
    done ) &
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $M --tag $T --seed $((s - 1)) --epochs 2 --batch 512 \
    --max-frames 5000000 --probe-every 0.5 --probe-plans 16000 2>&1 | tee $M/$T.log
  [ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
  .venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl
  $GPU scripts/smw_obj_train.py --eval $M/$T.npz --test-plans 10000000 2>&1 | tee $M/${T}_eval.log | grep -aE "^   test"
done
log "offline ensemble check: owm1 + owm2 + owm3 (+ owm1_R)"
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/cautious_check.py $M/owm1.npz $M/owm2.npz $M/owm3.npz \
  $M/owm1_R.npz --files 24 --risks 0,0.5,1,2,4 --caps 0,27 --out $M/cautious_check_seeds.json | tee $M/cautious_check_seeds.log
# the best setting among ensembles of at least the three independent models
read -r W RISK CAP < <(python3 -c "
import json
rows = [r for r in json.load(open('$M/cautious_check_seeds.json')) if all(m in r['models'].split('+') for m in ('owm1', 'owm2', 'owm3'))]
b = max(rows, key=lambda r: r['value'])
print(','.join(f'$M/{m}.npz' for m in b['models'].split('+')), b['risk'], b['cap'] or 27)")
log "best independent ensemble offline: $W risk $RISK cap $CAP"
log "waiting for other play tests to finish ..."
while pgrep -f "[s]mw_wm_play.py" > /dev/null; do sleep 60; done
$GPU scripts/smw_wm_play.py "$W" --obj --workers 8 --plans 128 --cem 0 --mutations 8 --parts test --audit \
  --risk "$RISK" --gain-cap "$CAP" --tag ens_seeds > runs/smw/obj_f0/ens_seeds.log 2>&1
log "ens_seeds play: $(grep -aE '^test:' runs/smw/obj_f0/ens_seeds.log) | $(grep -a '^chosen plans' runs/smw/obj_f0/ens_seeds.log)"
log "reference owm1: chosen plans predicted P(dead) 0.021 real 0.507, gain 19.0 vs 9.7; play 0.253 0.265 0.276"
log "SEEDS DONE"
