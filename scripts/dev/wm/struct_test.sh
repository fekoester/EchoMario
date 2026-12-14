#!/bin/bash
# 2026-12-11: structured candidates (--struct-cands: 8 left-first + 8 up/down-first plans, stall_search.py) with ospF,
# 2 held-out runs, after the ensemble test (waits for its log line, not a pgrep pattern).
cd "$(dirname "$0")/../../.." || exit 1
until grep -q "DEATH PLAYS DONE" runs/smw/obj_f0/ens3_play.log 2>/dev/null; do sleep 60; done
PLAY_EXTRA="--struct-cands" DEATHS=runs/smw/obj_f0/deaths_sc scripts/dev/wm/death_play2.sh \
  runs/smw/obj_f0/models/ospF.npz sc_1 sc_2
python3 - <<'PY'
import json
for t in ('sc_1', 'sc_2'):
    d = json.load(open(f'runs/smw/obj_f0/models/ospF.{t}.play.json'))
    g = sum(x['goal'] for x in d); di = sum(x['died'] for x in d)
    print(f"  ospF {t}: progress {sum(x['progress'] for x in d) / 32:.3f}, goals {g}, died {di}, stalled {32 - g - di}")
PY
echo "STRUCT TEST DONE"
