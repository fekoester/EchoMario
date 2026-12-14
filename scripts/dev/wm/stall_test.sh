#!/bin/bash
# 2026-12-11: the rollout-trained models stall more (ospR 41% of episodes vs ospF 23%: alive, no progress for 300 steps).
# Stall mode: after 100 steps without progress the planner's death cost drops 20 -> 5. ospH and ospR, 2 runs each.
cd "$(dirname "$0")/../../.." || exit 1
until grep -q "EXTRA PLAYS DONE" runs/smw/obj_f0/ospH_extra_play.log 2>/dev/null; do sleep 60; done
M=runs/smw/obj_f0/models
for w in ospH ospR; do
  PLAY_EXTRA="--stall-steps 100 --stall-death-cost 5" DEATHS=runs/smw/obj_f0/deaths_stall \
    scripts/dev/wm/death_play2.sh $M/$w.npz st_${w}_1 st_${w}_2
done
python3 - <<'PY'
import json
for w in ('ospH', 'ospR'):
    for t in (f'st_{w}_1', f'st_{w}_2'):
        d = json.load(open(f'runs/smw/obj_f0/models/{w}.{t}.play.json'))
        g = sum(x['goal'] for x in d); di = sum(x['died'] for x in d)
        print(f"  {w} {t}: progress {sum(x['progress'] for x in d) / 32:.3f}, goals {g}, died {di}, stalled {32 - g - di}")
PY
echo "STALL TEST DONE"
