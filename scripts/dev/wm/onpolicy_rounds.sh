#!/bin/bash
# On-policy rounds for the world model ("DAgger for the model"): the planner plays the training levels with the
# current model (from random points of the teacher runs), and the game records what really happens after the plans
# it chooses (+ 7 random plans); the model is fine-tuned on all data so far; then the standard play test.
#   scripts/dev/wm/onpolicy_rounds.sh [first round] [last round] [minutes of collection per round]
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/wm_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
first=${1:-1}; last=${2:-3}; minutes=${3:-35}
prev=$M/wm1.npz
[ "$first" -gt 1 ] && prev=$M/wm_op$((first - 1)).npz
for r in $(seq "$first" "$last"); do
  out=runs/smw/wm_f0/op$r
  if [ ! -f $out/play.json ]; then
    log "round $r: recording with $prev for $minutes min ..."
    $GPU scripts/smw_wm_play.py $prev --workers 15 --record $out --until "$(date -d "+$minutes min" +%H:%M)" \
      2>&1 | tee runs/smw/wm_f0/op$r.log | grep --line-buffered -E "/\?|chosen plans \(|decisions in"
  fi
  extra=$(for i in $(seq 1 "$r"); do echo -n "runs/smw/wm_f0/op$i "; done)
  if [ ! -f $M/wm_op$r.npz ]; then
    log "round $r: fine-tuning $prev on the world-model data + $extra ..."
    $GPU scripts/smw_wm_train.py --data runs/smw/wm_f0 --extra $extra --init $prev --out $M --tag wm_op$r \
      --epochs 5 --lr 1.5e-4 2>&1 | tee $M/wm_op$r.log
  fi
  [ -f $M/wm_op$r.npz ] || { log "round $r: training failed"; exit 1; }
  for cfg in "std" "nocem --cem 0 --mutations 0"; do
    set -- $cfg
    tag=$1; shift
    $GPU scripts/smw_wm_play.py $M/wm_op$r.npz --workers 15 --tag $tag "$@" 2>&1 | tee $M/wm_op${r}_play_$tag.log \
      | grep -E "^(test|train):"
  done
  prev=$M/wm_op$r.npz
  log "round $r done"
done
log "ONPOLICY DONE"
