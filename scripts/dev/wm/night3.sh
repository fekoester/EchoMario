#!/bin/bash
# Night of 2026-12-06/07, part 3 (after night2.sh):
#   CPU: more mutated-level data from 02:45 (when night2's collection ends) until $1
#   GPU, after night2's variants: final world models on ALL data (wm_f0 + op1 + op2 + mut), flags from
#   runs/smw/wm_f0/final_flags.txt (read at start, so they can be chosen from the variants), seeds 0 1 2;
#   after each: diagnosis on the held-out levels, play test (std planner, with and without the student prior)
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
F=runs/smw/wm_f0/final
mkdir -p $F
S=runs/smw/expert_f0/models/r4ei2fast_fold0.npz
log() { echo "$(date '+%a %H:%M:%S') $*"; }
(
  until ! pgrep -f "[s]mw_wm_collect.py --fold 0 --part train --mutate" > /dev/null; do sleep 30; done
  log "more mutated-level data until $1 (14 workers, log runs/smw/wm_collect_mut2.log)"
  .venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part train --mutate --out runs/smw/wm_f0/mut \
    --workers 14 --until "$1" > runs/smw/wm_collect_mut2.log 2>&1
  log "collection done: $(ls runs/smw/wm_f0/mut/train | wc -l) files"
) &
log "waiting for night2's GPU queue ..."
until grep -q "NIGHT2 GPU QUEUE DONE" runs/smw/wm_night2.log; do sleep 30; done
until ! pgrep -f "[s]mw_wm_collect.py --fold 0 --part train --mutate" > /dev/null; do sleep 30; done
FLAGS=$(cat runs/smw/wm_f0/final_flags.txt 2>/dev/null)
log "final models, flags: ${FLAGS:-none}; mutated files: $(ls runs/smw/wm_f0/mut/train | wc -l)"
for seed in 0 1 2; do
  tag=wmall_s$seed
  if [ ! -f $F/$tag.npz ]; then
    log "training $tag"
    $GPU scripts/smw_wm_train.py --data runs/smw/wm_f0 --extra runs/smw/wm_f0/op1 runs/smw/wm_f0/op2 \
      runs/smw/wm_f0/mut/train --out $F --tag $tag --seed $seed $FLAGS > $F/$tag.log 2>&1
  fi
  echo "$tag $(tr '\r' '\n' < $F/$tag.log | grep -aE '^   test:' | tail -1 | cut -c1-250)"
  $GPU scripts/dev/wm/diag_test.py $F/$tag.npz > $F/$tag.diag.txt 2>&1
  grep -aE "Brier|decisions" $F/$tag.diag.txt | sed "s/^/  $tag diag /"
  for cfg in "std" "prior8 --student $S --prior 8"; do
    set -- $cfg
    t=$1; shift
    $GPU scripts/smw_wm_play.py $F/$tag.npz --workers 8 --tag $t "$@" > $F/${tag}_play_$t.log 2>&1
    echo "$tag $t: $(grep -aE '^(test|train):' $F/${tag}_play_$t.log | tr '\n' ' ')"
  done
done
log "NIGHT3 DONE"
