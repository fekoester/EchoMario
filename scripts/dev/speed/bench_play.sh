#!/bin/bash
# 2026-12-12: play speed of the fold-1 recipe-A model (ospF_f1) on fold 1's 16 held-out levels: one run with 8
# emulator workers (as death_play2.sh runs each play) vs two runs in one process with 16 workers (--tag a,b).
# Wall time, peak host memory (RSS of the process tree), mean progress. Model copied to /tmp (no output in runs/).
cd "$(dirname "$0")/../../.." || exit 1
R=/home/felix/Work/EchoMario/runs
LOG=${LOG:-$R/smw/speed_bench.log}
O=/tmp/claude-1000/speed_bench; mkdir -p $O; cp -n $R/smw/obj_f0/models/ospF_f1.npz $O/
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
for cfg in "${@:-8 b8_1}"; do
  set -- $cfg
  echo "$(date '+%H:%M:%S') play $2 with $1 workers" | tee -a $LOG
  t0=$(date +%s)
  PYTHONPATH=scripts $GPU scripts/smw_wm_play.py $O/ospF_f1.npz --obj --workers $1 --plans 128 --cem 0 --mutations 8 \
    --base $R/smw/astar_v4_dev --parts test --audit --risk 1 --gain-cap 27 --compile --wide-terrain --tag $2 --fold 1 \
    > $O/play_$2.log 2>&1 &
  pid=$!; peak=0
  while kill -0 $pid 2>/dev/null; do
    m=$(ps -eo pid,ppid,rss | awk -v p=$pid '$1==p||$2==p{s+=$3} END{print int(s/1024)}')
    [ "$m" -gt "$peak" ] && peak=$m; sleep 5
  done
  for t in ${2//,/ }; do
    prog=$(python3 -c "import json,numpy as np;d=json.load(open('$O/ospF_f1.$t.play.json'));print(f'{np.mean([x[\"progress\"] for x in d]):.3f} over {len(d)} episodes')" 2>&1)
    echo "  $t: progress $prog" | tee -a $LOG
  done
  echo "$(date '+%H:%M:%S') play $2: $(( $(date +%s) - t0 )) s wall, peak RSS ~$peak MB (process + direct children)" | tee -a $LOG
done
