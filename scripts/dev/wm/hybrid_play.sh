#!/bin/bash
# Hybrid diagnosis (2026-12-13): where does the world-model planner lose against the oracle? The same 32 candidates
# per decision (the planner's scheme, drawn in the emulator process) are judged by the model (ospFR) AND played in the
# real game; each mode mixes the two (smw_wm_play.py --hybrid, ObjPlanner.hybrid):
#   M model only | O real only (oracle) | H1 real death/goal + model ground | H2 model death/goal + real ground |
#   H3 model's top 4, real pick | H4 real while a rare object / tile is near Mario, else model.
# Fold 0 held-out levels x starts 0 / 20, every mode. Per-decision logs (all candidates: model P(dead) / P(goal) /
# ground, real status / ground, chosen, novelty) -> runs/smw/hybrid/log/ (ROM-derived states are not in them; the
# death spots in runs/smw/hybrid/deaths are: never commit). Analysis: scripts/dev/wm/hybrid_report.py.
#   scripts/dev/wm/hybrid_play.sh [tag] [extra args]
cd "$(dirname "$0")/../../.." || exit 1
T=${1:-hy1}; shift
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
mkdir -p runs/smw/hybrid
PYTHONPATH=scripts $GPU scripts/smw_wm_play.py runs/smw/obj_f0/models/ospFR.npz --obj --workers 15 --parts test \
  --hybrid 32 --modes M,O,H1,H2,H3,H4 --gain-cap 27 --compile --wide-terrain --tag $T \
  --hybrid-log runs/smw/hybrid/log --save-deaths runs/smw/hybrid/deaths "$@"
echo "HYBRID DONE $(date +%H:%M)"
