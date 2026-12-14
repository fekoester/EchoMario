#!/bin/bash
# Play test of the sparse world models (2026-12-09): once osp1..3 are trained (sparse_train.sh prints SPARSE DONE),
# the sparse 3-model ensemble plays the held-out levels with the audit at risk 1 (best slot setting: 0.331), 0.5 and
# 2, and the slot ensemble owm1..3 at risk 1 plays again with the fast code (fp16, compile) as a second run of the
# current best. All with the 27-tile gain cap. Then the audit summary and the paired comparison with owm1.
#   scripts/dev/wm/sparse_play.sh
cd "$(dirname "$0")/../../.." || exit 1
M=runs/smw/obj_f0/models
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for osp1 / osp3 (sparse_train.sh) ..."
until grep -qa "SPARSE DONE\|no model" runs/smw/obj_f0/sparse_train.log; do sleep 60; done
grep -qa "no model" runs/smw/obj_f0/sparse_train.log && { log "a sparse model is missing"; exit 1; }
grep -aA14 "held-out, all plans" runs/smw/obj_f0/sparse_train.log
SP=$M/osp1.npz,$M/osp2.npz,$M/osp3.npz
SL=$M/owm1.npz,$M/owm2.npz,$M/owm3.npz
PLAY_EXTRA="--compile" scripts/dev/wm/cautious_play.sh "sp_r1|$SP|1|27" "sp_r05|$SP|0.5|27" "sp_r2|$SP|2|27" \
  "ens3_r1c|$SL|1|27"
.venv/bin/python scripts/dev/wm/audit_report.py $M/owm1.audit.play.json $M/owm1.ens3_r1.play.json \
  $M/owm1.ens3_r1c.play.json $M/osp1.sp_r1.play.json $M/osp1.sp_r05.play.json $M/osp1.sp_r2.play.json 2>&1 | \
  grep -aE "play.json|chosen plans:"
.venv/bin/python scripts/dev/wm/compare_plays.py owm1=owm1.std,owm1.audit,owm1.p3 slot_r1=owm1.ens3_r1,owm1.ens3_r1c \
  sp_r1=osp1.sp_r1 sp_r05=osp1.sp_r05 sp_r2=osp1.sp_r2
log "SPARSE PLAY DONE"
