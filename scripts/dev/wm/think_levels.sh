#!/bin/bash
# Think videos (2026-12-12): world-model planner (recipe A, fold 0: ospF) and oracle on the same held-out levels and
# starts. Model recordings run one after another on the GPU, oracle recordings in parallel on the CPU, then all videos
# are rendered (runs/smw/videos/think/, ROM-derived: never commit). Usage: scripts/dev/wm/think_levels.sh [LEVEL ...]
cd "$(dirname "$0")/../../.." || exit 1
LEVELS=${*:-VanillaDome5 ChocolateIsland2 L54 LE8}
O=runs/smw/videos/think
mkdir -p $O
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
for lv in $LEVELS; do
  [ -f $O/${lv}_0_oracle.pkl ] || PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python -W ignore scripts/dev/wm/think_oracle.py \
    --level $lv --out $O/${lv}_0_oracle.pkl > $O/${lv}_0_oracle.log 2>&1 &
done
for lv in $LEVELS; do
  [ -f $O/${lv}_0_model.pkl ] || PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/think_record.py \
    runs/smw/obj_f0/models/ospF.npz --level $lv --out $O/${lv}_0_model.pkl > $O/${lv}_0_model.log 2>&1
  tail -1 $O/${lv}_0_model.log
done
wait
for lv in $LEVELS; do for who in model oracle; do
  [ -f $O/${lv}_0_$who.mp4 ] || PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python -W ignore scripts/dev/wm/think_video.py \
    $O/${lv}_0_$who.pkl --out $O/${lv}_0_$who.mp4 2>&1 | tail -1
done; done
echo "THINK VIDEOS DONE $(date +%H:%M)"
