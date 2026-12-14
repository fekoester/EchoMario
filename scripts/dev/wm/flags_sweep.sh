#!/bin/bash
# Level-wide flags test (2026-12-10): water levels are 12% of held-out frames and the swimming drift has a systematic
# bias; the flags (water level, layer 2) were recorded but never given to the model. w10 + previous button +
# --level-flags, quick runs (100 files, 1 epoch, seeds 0 / 1) vs prev / prev_s1 (input_sweep.sh); drift overall
# (arch_diag) and per situation incl. water (drift_breakdown). Waits for GPU memory (ospB2 training).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
O=runs/smw/obj_f0/sweep
log() { echo "$(date '+%a %H:%M:%S') $*"; }
gpu_free() { echo $(( 16 - $(rocm-smi --showmeminfo vram | grep -a Used | awk '{print int($NF/1e9)}') )); }
while pgrep -f "[-]-tag ospB2" > /dev/null || [ "$(gpu_free)" -lt 6 ] || [ "$(free -m | awk '/Mem/{print $7}')" -lt 10000 ]; do sleep 60; done
run() {
  local T=$1; shift
  log "$T: $*"
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $O --tag $T --arch sparse --epochs 1 \
    --max-files 100 --test-files 40 --test-plans 4000 --batch 512 --compile --log-every 500 \
    --w-move 10 --w-mcont 10 --prev-act --level-flags "$@" > $O/$T.log 2>&1 || log "$T FAILED: $(grep -a Error $O/$T.log | tail -1)"
}
run flags --seed 0
run flags_s1 --seed 1
$GPU scripts/dev/wm/arch_diag.py $O/prev.npz $O/flags.npz $O/prev_s1.npz $O/flags_s1.npz --files 30 --lflags 2>&1 | \
  grep -aE "one step|mv_|dead_|k= ?(4|8|16|30) (mario |mario_med|mario_p90|spr |lost)"
for m in prev flags prev_s1 flags_s1; do
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/drift_breakdown.py $O/$m.npz --k 8 --lflags 2>&1 | grep -aE "plans, Mario|water|sprite_near"
done
log "FLAGS SWEEP DONE"
