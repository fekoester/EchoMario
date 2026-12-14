#!/bin/bash
# After scripts/dev/wm/collect_f0.sh: train the world model on the fold-0 training levels (transfer check on the
# held-out levels every epoch), then play the standard test with the model as the only simulator.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for the data collection ..."
until grep -q '^STOPPED' runs/smw/wm_collect_test.log 2>/dev/null; do sleep 30; done
log "data: $(ls runs/smw/wm_f0/train | wc -l) training-level jobs, $(ls runs/smw/wm_f0/test | wc -l) held-out jobs"
mkdir -p runs/smw/wm_f0/models
[ -f runs/smw/wm_f0/models/wm1.npz ] || env -u HSA_OVERRIDE_GFX_VERSION ~/venvs/rocm/bin/python -W ignore \
  scripts/smw_wm_train.py --data runs/smw/wm_f0 --out runs/smw/wm_f0/models --tag wm1 --epochs 15 \
  2>&1 | tee runs/smw/wm_f0/models/wm1.log
[ -f runs/smw/wm_f0/models/wm1.npz ] || { log "training failed"; exit 1; }
log "playing with the world model ..."
env -u HSA_OVERRIDE_GFX_VERSION ~/venvs/rocm/bin/python -W ignore scripts/smw_wm_play.py \
  runs/smw/wm_f0/models/wm1.npz --workers 15 --tag std 2>&1 | tee runs/smw/wm_f0/models/wm1_play.log
log "WM DONE"
