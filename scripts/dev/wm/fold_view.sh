#!/bin/bash
# Live view of a fold chain (2026-12-11; CHAIN=ft for chain_ft.sh, default cd): current training (progress bar, speed, ETA, latest probe), running plays,
# and the 4-fold play table (oracle, A, B, C, D per fold; each recipe vs A over the levels both have).
cd "$(dirname "$0")/../../.." || exit 1
M=runs/smw/obj_f0/models
C=${CHAIN:-cd}; L=runs/smw/obj_f0/chain_$C.log
case $C in ft) CMP="--recipes T,U,B,A --ref T";; ceiling) CMP="--recipes L,T,A --ref T";; *) CMP="";; esac
while true; do
  out=$(
    echo "chain_$C.sh  $(date '+%H:%M:%S')   (A = ospF recipe, B = +rollout, C = +hist 8, D = +up/down plans; fine-tune 1 epoch from A: T = same data, U = D's data, L = + held-out level recordings)"
    tail -4 $L
    T=$(grep -a "training" $L | tail -1 | awk '{print $4}')
    if [ -n "$T" ] && [ ! -f $M/$T.npz ]; then
      echo; echo "$T:"; tr '\r' '\n' < $M/$T.log | grep -a " ep " | tail -1 | cut -c1-180
      tr '\r' '\n' < $M/$T.log | grep -a "PROBE" | tail -2 | cut -c1-150
    fi
    echo; echo "plays running: $(ps -eo args | grep -a "[s]mw_wm_play.py" | grep -oE "tag [^ ]+" | tr '\n' ' ')"
    echo; python3 scripts/dev/wm/fold_compare.py $CMP 2>&1 | grep -v " -$"
  )
  printf '\033[H\033[2J%s\n' "$out"
  sleep 20
done
