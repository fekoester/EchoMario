#!/bin/bash
# 2026-12-11: in stalled episodes the rollout-trained models imagine 7.5-9 tiles of gain that do not happen (ospF 4.5):
# a progress misprediction, not caution (stall_test.sh: lower death cost alone keeps 12 of 32 stalls). Stall mode with
# exploration: after 60 steps without progress, +-8 tiles of random noise on plan values and death cost 10. ospH, 2 runs.
cd "$(dirname "$0")/../../.." || exit 1
until grep -q "STALL TEST DONE" runs/smw/obj_f0/stall_test.log 2>/dev/null; do sleep 60; done
PLAY_EXTRA="--stall-steps 60 --stall-noise 8 --stall-death-cost 10" DEATHS=runs/smw/obj_f0/deaths_stall \
  scripts/dev/wm/death_play2.sh runs/smw/obj_f0/models/ospH.npz st2_ospH_1 st2_ospH_2
python3 - <<'PY'
import json
for t in ('st2_ospH_1', 'st2_ospH_2'):
    d = json.load(open(f'runs/smw/obj_f0/models/ospH.{t}.play.json'))
    g = sum(x['goal'] for x in d); di = sum(x['died'] for x in d)
    print(f"  ospH {t}: progress {sum(x['progress'] for x in d) / 32:.3f}, goals {g}, died {di}, stalled {32 - g - di}")
PY
echo "STALL TEST2 DONE"
