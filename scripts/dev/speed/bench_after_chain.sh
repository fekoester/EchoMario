#!/bin/bash
# 2026-12-12: speed / memory benchmark of the optimizations on branch speed-data, run when the GPU is free (after
# chain_cd.sh). Training: profile 50 batches (after 20 warm-up) of the fold-1 recipe-A setup with the old storage
# (--dense-frames) and the compact one, then the compact one with batch 1024 / 2048: ms per batch, GPU busy, top
# kernels, GPU memory. Play: ospF_f1 on fold 1, one 8-worker run alone vs two runs in one 16-worker process.
cd "$(dirname "$0")/../../.." || exit 1
R=/home/felix/Work/EchoMario/runs
LOG=$R/smw/speed_bench.log
log() { echo "$(date '+%a %H:%M:%S') $*" | tee -a $LOG; }
until grep -q "CHAIN CD DONE" $R/smw/obj_f0/chain_cd.log 2>/dev/null; do sleep 60; done
until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 20 ]; do sleep 60; done
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
prof() {  # label extra...
  local L=$1; shift
  log "profile $L: $*"
  PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --data $R/smw/obj_fold1 --out /tmp/claude-1000/speed_bench \
    --tag bench --arch sparse --seed 0 --compile --test-files 20 --probe-every 0 --w-move 10 --w-mcont 10 --prev-act \
    --frame-input --max-files 355 --epochs 3 --profile 50 "$@" 2>&1 | \
    grep -aE "GB on the GPU|profile:|^  +[0-9.]+ ms|Error|Traceback|GPU peak" | head -20 | tee -a $LOG
}
prof dense512 --batch 512 --dense-frames
prof sparse512 --batch 512
prof sparse512hist --batch 512 --hist 8
prof sparse1024 --batch 1024
prof sparse2048 --batch 2048
M=$R/smw/obj_f0/models
for cfg in "8 benchA_1" "16 benchB_1,benchB_2"; do
  set -- $cfg
  log "play $2 with $1 workers"
  t0=$(date +%s)
  PYTHONPATH=scripts $GPU scripts/smw_wm_play.py $M/ospF_f1.npz --obj --workers $1 --plans 128 --cem 0 --mutations 8 \
    --base $R/smw/astar_v4_dev --parts test --audit --risk 1 --gain-cap 27 --compile --wide-terrain --tag $2 --fold 1 2>&1 | \
    grep -aE "test: wm|decisions in|Error|Traceback" | tee -a $LOG
  log "play $2: $(( $(date +%s) - t0 )) s wall"
done
log "SPEED BENCH DONE"
