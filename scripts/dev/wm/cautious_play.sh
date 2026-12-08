#!/bin/bash
# Cautious planner (2026-12-08): the planner exploits world-model errors (chosen plans: predicted P(dead) 0.02, real
# 0.51), and on-policy fine-tuning (owm1_P) did not change that. So the planner distrusts the model instead: several
# world models imagine every plan, P(dead) and ground use mean +- risk * std over the models, and imagined ground is
# capped (smw_wm_play.py --risk, --gain-cap). Settings chosen by scripts/dev/wm/cautious_check.py (offline, recorded
# held-out plans). Every config plays the held-out levels with --audit (chosen plans played out in the real game).
#   [PLAY_EXTRA="--compile"] scripts/dev/wm/cautious_play.sh "<tag>|<weights,...>|<risk>|<cap>" ...
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for other play tests to finish ..."
while pgrep -f "[s]mw_wm_play.py" > /dev/null; do sleep 30; done
PIDS=()
LOGS=()
for cfg in "$@"; do
  IFS='|' read -r tag w risk cap <<< "$cfg"
  log "play $tag: models $w, risk $risk, gain cap $cap"
  $GPU scripts/smw_wm_play.py "$w" --obj --workers 8 --plans 128 --cem 0 --mutations 8 --parts test --audit \
    --risk "$risk" --gain-cap "$cap" --tag "$tag" $PLAY_EXTRA > "runs/smw/obj_f0/$tag.log" 2>&1 &
  PIDS+=($!)
  LOGS+=("runs/smw/obj_f0/$tag.log")
done
tail -F "${LOGS[@]}" &
TAIL=$!
wait "${PIDS[@]}"
kill $TAIL
log "results (held-out, 32 episodes each):"
for cfg in "$@"; do
  IFS='|' read -r tag w risk cap <<< "$cfg"
  echo "  $tag: $(grep -aE '^test:' runs/smw/obj_f0/$tag.log) | $(grep -a '^chosen plans' runs/smw/obj_f0/$tag.log)"
done
log "reference owm1: chosen plans predicted P(dead) 0.021 real 0.507, gain 19.0 vs 9.7; play 0.253 0.265 0.276"
log "CAUTIOUS PLAY DONE"
