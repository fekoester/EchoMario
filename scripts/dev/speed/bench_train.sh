#!/bin/bash
# 2026-12-12: profile the training step (50 batches after 20 warm-up) of the fold-1 recipe-A setup in several
# configurations: ms per batch, GPU busy, top kernels, GPU memory. Usage: bench_train.sh "label|extra args" ...
cd "$(dirname "$0")/../../.." || exit 1
R=/home/felix/Work/EchoMario/runs
LOG=${LOG:-$R/smw/speed_bench.log}
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
for spec in "$@"; do
  L=${spec%%|*}; X=${spec#*|}
  echo "$(date '+%H:%M:%S') profile $L: $X" | tee -a $LOG
  PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --data $R/smw/obj_fold1 --out /tmp/claude-1000/speed_bench \
    --tag bench --arch sparse --seed 0 --compile --test-files 20 --probe-every 0 --w-move 10 --w-mcont 10 --prev-act \
    --frame-input --max-files ${FILES:-355} --epochs 3 --profile ${NPROF:-50} $X 2>&1 | \
    grep -aE "GB on the GPU|profile:|timing:|^  +[0-9.]+ ms|Error|Traceback|error" | head -${TOP:-22} | tee -a $LOG
done
echo "$(date '+%H:%M:%S') BENCH TRAIN DONE" | tee -a $LOG
