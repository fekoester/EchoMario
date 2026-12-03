"""Show how an astar_eval episode ended: replays the recorded actions, prints the last decisions with Mario's
state and the teacher scores.
   PYTHONPATH=scripts .venv/bin/python scripts/dev/astar/replay_eval.py runs/smw/astar_eval/F.json Forest5 12"""
import json
import sys

from smw_imitation import grid_kwargs

from echomario.envs.smw_env import ACTION_NAMES, SMWEnv

cfg = json.load(open('runs/smw/v3_all/results.json'))['config']
row = next(r for r in json.load(open(sys.argv[1]))['rows'] if r['level'] == sys.argv[2])
n_show = int(sys.argv[3]) if len(sys.argv) > 3 else 12
env = SMWEnv(row['level'], max_steps=10**9, stagnation_steps=10**9, **grid_kwargs(cfg))
env.reset()
env.set_render(False)
rows = []
for t, a in enumerate(row['actions']):
    if t % 4 == 0:
        m = env.mario()
        rows.append((t // 4, m['x'], m['y'], m['vx'], m['vy'], m['on_ground'], ACTION_NAMES[a], row['scores'][t // 4]))
    env.step(a)
print({k: v for k, v in row.items() if k not in ('actions', 'scores')})
for r in rows[-n_show:]:
    print(*r)
