#!/bin/bash
# Morning 2026-12-07, after morning5.sh: on-policy data on MUTATED training levels (the world-model planner, no student
# prior, plays new situations and every 2nd decision its chosen plan + 7 random plans are branched with real outcomes),
# until $1; then a model on all data + this (3 epochs) and wide tests (morning5.sh).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
log() { echo "$(date '+%a %H:%M:%S') $*"; }
until grep -q "MORNING5 wmall3 DONE\|no model" runs/smw/wm_morning5.log 2>/dev/null; do sleep 30; done
log "on-policy recording on mutated levels with wmall3 until $1"
$GPU scripts/smw_wm_play.py runs/smw/wm_f0/final/wmall3.npz --record runs/smw/wm_f0/opm --mutate --until "$1" \
  --workers 12 > runs/smw/wm_f0/opm.log 2>&1
log "recorded $(ls runs/smw/wm_f0/opm/*.npz | wc -l) episodes; $(tail -2 runs/smw/wm_f0/opm.log | head -1 | cut -c1-200)"
EXTRA_DATA=runs/smw/wm_f0/opm scripts/dev/wm/morning5.sh wmall3opm
