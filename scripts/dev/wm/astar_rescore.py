#!/usr/bin/env python
"""Replays every A* teacher run (runs/smw/astar_v4_dev/data) in the current SMWEnv and scores it like the oracles
(progress, goal, died, rooms) -> runs/smw/wm_f0/astar_rescored.json (2026-12-12: A* vs oracle2 on the same levels; all 92
rescored values equal the stored ones). PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/astar_rescore.py"""
import json, glob
import numpy as np
from pathlib import Path
from echomario.envs.smw_env import SMWEnv, grid_kwargs
cfg = json.loads(Path('runs/smw/astar_v4_dev/results.json').read_text())['config']
out = []
for f in sorted(glob.glob('runs/smw/astar_v4_dev/data/iter0_*.npz')):
    z = np.load(f)
    env = SMWEnv(str(z['level']), max_steps=10**6, stagnation_steps=10**6, **grid_kwargs(cfg))
    env.through_exits = bool(z['through_exits'])
    _o, info = env.reset(); env.set_render(False)
    for _ in range(int(z['noop'])): _o,_r,_t,_u,info = env.step(0)
    n = 0
    for a in z['actions']:
        _o,_r,te,tr,info = env.step(int(a)); n += 1
        if te or tr: break
    env.close()
    out.append({'file': Path(f).name, 'level': str(z['level']), 'noop': int(z['noop']), 'through_exits': bool(z['through_exits']),
                'steps': n, 'progress': float(info['progress']), 'goal': bool(info['reached_goal']), 'died': bool(info['died']),
                'rooms': int(info['room']), 'stored': [float(z['progress']), bool(z['goal']), bool(z['died'])]})
    print(out[-1], flush=True)
json.dump(out, open('runs/smw/wm_f0/astar_rescored.json', 'w'), indent=1)
