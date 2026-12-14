"""Replay recorded actions to a step, then let a fresh teacher play on, printing each decision.
   PYTHONPATH=scripts .venv/bin/python scripts/dev/astar/follow.py run.npz STEP N [config JSON]
   (npz with level + actions, e.g. made from an astar_eval row)"""
import json, sys
import numpy as np
from smw_imitation import grid_kwargs
from echomario.envs.smw_env import SMWEnv, ACTION_NAMES
from echomario.experts.smw_astar import AStarConfig, SMWAStar
cfg = json.load(open('runs/smw/v3_all/results.json'))['config']
z = np.load(sys.argv[1]); t0 = int(sys.argv[2]); n = int(sys.argv[3])
extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
env = SMWEnv(str(z['level']), max_steps=10**9, stagnation_steps=10**9, **grid_kwargs(cfg)); env.reset(); env.set_render(False)
for a in z['actions'][:t0]:
    env.step(int(a))
T = SMWAStar(AStarConfig(**extra))
for d in range(n):
    m = env.mario()
    sc = T.scores(env); a = T.choose(sc)
    path = T._paths.get(a, [a])
    orig = env.get_sim_state()
    for p in path:
        for _ in range(4): env.step(int(p))
    e = env.mario(); env.set_sim_state(orig)
    print(f"{t0//4+d:3d} x {m['x']:4d} y {m['y']:3d} vx {m['vx']:3d} g {int(m['on_ground'])} -> {ACTION_NAMES[a]:15s} {sc[a]:7.1f}"
          f"  plan {len(path):2d} -> x {e['x']} y {e['y']}  stall {T._stall_x} ahead {sorted(T._ahead_used)} resc {T.rescued}", flush=True)
    done = False
    for _ in range(4):
        _, _, te, tr, info = env.step(a)
        if te or tr: done = True; break
    if done:
        print('end', info.get('died'), info.get('progress')); break
