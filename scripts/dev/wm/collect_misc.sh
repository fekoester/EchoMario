#!/bin/bash
# Small object recording with the extra RAM fields (smw_objects SPR_MISC / MISC_FIELDS, 2026-12-10), to test whether
# they make the sprites' movement determined (sprite_determinism.py --misc). Same collector as collect_objects.sh.
#   scripts/dev/wm/collect_misc.sh UNTIL WORKERS   -> runs/smw/obj_misc/train
cd "$(dirname "$0")/../../.." || exit 1
echo 1000 > /proc/self/oom_score_adj  # first victim for the OOM killer
export PYTHONPATH=scripts
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part train --objects --out runs/smw/obj_misc \
  --workers "${2:-5}" --until "$1" 2>&1 | tee runs/smw/obj_misc_collect.log
