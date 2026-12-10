#!/bin/bash
# Copy of death_play.sh with $PLAY_EXTRA (extra planner arguments). Held-out plays of a model that save every death spot (smw_wm_play.py --save-deaths): the emulator state, objects and
# played plan of the last 12 decisions before each death -> runs/smw/obj_f0/deaths/ (ROM-derived: never commit).
# Then scripts/dev/wm/death_audit.py. Usage: scripts/dev/wm/death_play.sh <weights.npz> <tag> [<tag> ...]
cd "$(dirname "$0")/../../.."
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
W=$1; shift
PIDS=()
for tag in "$@"; do
  # one play needs ~3.5 GB (planner) + 8 x ~0.3 GB (emulators): with < 16 GB available, the previous one finishes first
  if [ ${#PIDS[@]} -gt 0 ] && [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 16 ]; then
    wait "${PIDS[-1]}"
  fi
  PYTHONPATH=scripts $GPU scripts/smw_wm_play.py "$W" --obj --workers 8 --plans 128 --cem 0 --mutations 8 --parts test \
    --audit --risk 1 --gain-cap 27 --compile --wide-terrain --tag "$tag" $PLAY_EXTRA --save-deaths "${DEATHS:-runs/smw/obj_f0/deaths}" --save-snaps runs/smw/obj_f0/snaps \
    > "runs/smw/obj_f0/$tag.log" 2>&1 &
  PIDS+=($!)
  sleep 120  # let it reach its working size before the memory check of the next one
done
wait "${PIDS[@]}" 2>/dev/null
echo "DEATH PLAYS DONE $(date +%H:%M)"
