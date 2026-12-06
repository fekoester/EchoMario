#!/bin/bash
# Bigger transformers on all saved data (fold 0): A* teacher + DAgger r1-4 + A* random starts + expert iteration
# rounds 1-2 (iters 0,1,2,3,4,11,12,13,14,30,40,41; 240k decisions). Same settings as S = r4ei2c16e36 (1.2 M,
# chunk 16, 36 epochs, no dropout), only the size changes. Each model is tested alone, then with the best lookahead
# (k10 h120 stuck15) on the CPU in the background while the next size trains on the GPU.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
PY=".venv/bin/python -W ignore"
OUT=runs/smw/size_f0
mkdir -p $OUT
log() { echo "$(date '+%a %H:%M:%S') $*"; }
D="runs/smw/astar_v4_dev/data runs/smw/dagger_tf_f0/data runs/smw/astar_starts/data runs/smw/expert_f0/data"
pids=()
for cfg in "M 256 6 8 32" "L 384 8 8 64" "XL 512 12 8 64"; do
  set -- $cfg
  tag=tf$1
  if [ ! -f $OUT/${tag}_fold0.npz ]; then
    log "training $tag (d $2, layers $3, heads $4, CNN width $5) ..."
    env -u HSA_OVERRIDE_GFX_VERSION ~/venvs/rocm/bin/python -W ignore scripts/smw_transformer_train.py --data $D \
      --iters 0,1,2,3,4,11,12,13,14,30,40,41 --fold 0 --out $OUT --tag $tag --epochs 36 \
      --d $2 --layers $3 --heads $4 --width $5 2>&1 | tee $OUT/$tag.log
  fi
  [ -f $OUT/${tag}_fold0.npz ] || { log "$tag training failed"; continue; }
  [ -f $OUT/${tag}_fold0.closed.json ] || $PY scripts/smw_transformer_eval.py $OUT/${tag}_fold0.npz --fold 0 --workers 14
  log "lookahead test of $tag in the background (log $OUT/${tag}_lookahead.log) ..."
  prev=${pids[-1]:-}
  (  # one lookahead test at a time: wait for the previous one
    [ -n "$prev" ] && while kill -0 "$prev" 2>/dev/null; do sleep 30; done
    nice -n 5 $PY scripts/smw_lookahead.py $OUT/${tag}_fold0.npz --k 10 --horizon 120 --select stuck --stuck 15 \
      --out runs/smw/lookahead --workers 12 --tag ${tag}_k10_h120_stuck15 > $OUT/${tag}_lookahead.log 2>&1
  ) &
  pids+=($!)
done
log "waiting for the lookahead tests ..."
wait "${pids[@]}"
for t in M L XL; do grep -aE "test:|train:" $OUT/tf${t}_lookahead.log | sed "s/^/tf$t /"; done
log "SIZE SWEEP DONE"
