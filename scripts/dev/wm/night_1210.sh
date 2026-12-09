#!/bin/bash
# Night 2026-12-10: when the first extra-fields recording (collect_misc.sh, until 03:20) has stopped, continue the
# train recording until 07:00 with 7 workers (ospB training is over by then, so its CPU core is free).
cd "$(dirname "$0")/../../.." || exit 1
until grep -qa "STOPPED" runs/smw/obj_misc_collect.log 2>/dev/null; do sleep 60; done
echo "$(date +%H:%M) first recording stopped; continuing until 07:00"
cp runs/smw/obj_misc_collect.log runs/smw/obj_misc_collect_1.log
scripts/dev/wm/collect_misc.sh 07:00 7
