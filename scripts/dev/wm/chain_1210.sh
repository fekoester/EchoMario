#!/bin/bash
# Night chain 2026-12-10 after the play tests (play_1210.log): extra-fields sweep, a second all-data model with the
# previous button (seed 1) and the 3-model ensemble play (ospA + ospB + ospB2, risk 1, wide terrain). Every step waits
# for >= 10 GB available host memory.
cd "$(dirname "$0")/../../.." || exit 1
M=runs/smw/obj_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
mem_ok() { while [ "$(free -m | awk '/Mem/{print $7}')" -lt 10000 ]; do log "waiting for memory ($(free -m | awk '/Mem/{print $7}') MB)"; sleep 60; done; }
until grep -qa "CAUTIOUS PLAY DONE" runs/smw/obj_f0/play_1210.log; do sleep 60; done
log "plays done"; mem_ok
scripts/dev/wm/misc_sweep.sh > runs/smw/obj_misc/misc_sweep.log 2>&1
log "misc sweep done"; mem_ok
SEED=1 scripts/dev/wm/alldata_train.sh ospB2 --w-move 10 --w-mcont 10 --prev-act > runs/smw/obj_f0/alldata_train_ospB2.log 2>&1
log "ospB2 done"; mem_ok
[ -f $M/ospB2.npz ] && PLAY_EXTRA="--compile --wide-terrain" scripts/dev/wm/cautious_play.sh \
  "spABB2_w|$M/ospB.npz,$M/ospA.npz,$M/ospB2.npz|1|27" > runs/smw/obj_f0/play_ens_1210.log 2>&1
log "CHAIN DONE"
