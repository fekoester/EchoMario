#!/bin/bash
# 2026-12-11: training data from mutated training levels whose spawned sprites are drawn from the game's whole sprite
# catalogue (scripts/dev/wm/sprite_probe.py: 169 usable numbers), 3x the usual spawns; objects + extra RAM fields.
# The held-out levels end where an object appears that the training levels lack (docs/world_model.md, killer spots).
# Usage: scripts/dev/wm/collect_rand.sh <until HH:MM> [workers]
cd "$(dirname "$0")/../../.." || exit 1
echo 1000 > /proc/self/oom_score_adj  # first victim for the OOM killer
export PYTHONPATH=scripts
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part train --objects --mutate \
  --mutate-sprites runs/smw/sprite_probe.json --out runs/smw/obj_rand --workers "${2:-10}" --until "$1" 2>&1 | \
  tee -a runs/smw/obj_rand_collect.log
