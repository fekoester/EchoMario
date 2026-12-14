#!/bin/bash
# 2026-12-11: play checkpoints while a model trains (Felix: the play column must not only come at the end). When the
# probe curve of <tag> reaches each given epoch, the best weights so far (<tag>_best.npz) are copied to <tag>_e<E>.npz
# and played once on the held-out levels (32 episodes; one play at a time: training keeps ~13 of 16 GB VRAM).
# Usage: scripts/dev/wm/ckpt_play.sh <tag> <epoch> [<epoch> ...]
cd "$(dirname "$0")/../../.." || exit 1
M=runs/smw/obj_f0/models
T=$1; shift
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
for E in "$@"; do
  until python3 -c "import json,sys; c=[json.loads(l) for l in open('$M/${T}_curve.jsonl') if l.strip()]; sys.exit(0 if any(r['epoch']>=$E-1e-6 and 'test_brier30' in r for r in c) else 1)" 2>/dev/null; do
    sleep 30
  done
  cp $M/${T}_best.npz $M/${T}_e$E.npz
  echo "$(date '+%H:%M') playing ${T}_e$E"
  PYTHONPATH=scripts $GPU scripts/smw_wm_play.py $M/${T}_e$E.npz --obj --workers 12 --plans 128 --cem 0 --mutations 8 \
    --parts test --audit --risk 1 --gain-cap 27 --compile --wide-terrain --tag ck > runs/smw/obj_f0/${T}_e${E}_play.log 2>&1
  tail -1 runs/smw/obj_f0/${T}_e${E}_play.log
done
echo "CKPT PLAYS DONE"
