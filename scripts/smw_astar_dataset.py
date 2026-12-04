#!/usr/bin/env python
"""
Turns recorded A* teacher runs (scripts/dev/astar/astar_eval.py output: actions + the teacher's scores for all
10 buttons at every decision) into training data in the smw_imitation.py --save-data format, so that
smw_readout_lab.load_episodes / attach_streams / replay_features and the student scripts can use them.

    PYTHONPATH=scripts .venv/bin/python scripts/smw_astar_dataset.py runs/smw/astar_eval/T_hard.json \
        runs/smw/astar_eval/T_wide.json --out runs/smw/astar_v4 --workers 8

No observations are stored: the emulator is deterministic, so replaying the actions rebuilds every state.
A decision lasts 4 steps, except that passing a door / pipe ends it early (as in astar_eval.py); the replay
here finds those room changes and so the step at which each decision was made (sample_pos). The replay also
checks that the run ends the way it was recorded (goal / died / rooms).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

CFG = json.load(open('runs/smw/v3_all/results.json'))['config']  # the observation encoding of the v3 data


def convert(arg) -> dict:
    row, through = arg
    level, rep, actions = row['level'], int(row.get('rep', 0)), [int(a) for a in row['actions']]
    env = SMWEnv(level, max_steps=10 ** 9, stagnation_steps=10 ** 9, **grid_kwargs(CFG))
    env.through_exits = through
    env.reset()
    env.set_render(False)
    for _ in range(3 * rep):
        env.step(0)
    sample_pos, k, info = [0], 0, {}
    for p, a in enumerate(actions):
        room = env.room
        _, _, te, tr, info = env.step(a)
        k += 1
        if p + 1 < len(actions) and (env.room != room or k == 4):
            sample_pos.append(p + 1)
            k = 0
    env.close()
    scores = np.asarray(row['scores'], np.float32)
    ok = (len(sample_pos) == len(scores) and bool(info.get('reached_goal')) == row['goal']
          and env.room == row.get('rooms', 0))
    return {'level': level, 'rep': rep, 'ok': ok, 'n_dec': len(scores), 'n_pos': len(sample_pos),
            'record': {'level': level, 'spec': level, 'noop': 3 * rep, 'prefix': np.zeros(0, np.int8),
                       'end_fraction': 0.0, 'mutate': -1, 'through_exits': through,
                       'steps': np.arange(len(actions), dtype=np.int32), 'actions': np.asarray(actions, np.int8),
                       'sample_pos': np.asarray(sample_pos[:len(scores)], np.int64), 'scores': scores,
                       'labels': np.asarray(actions, np.int64)[sample_pos[:len(scores)]],
                       'goal': row['goal'], 'died': row['died'], 'rooms': row.get('rooms', 0),
                       'progress': row['progress']}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+', help='astar_eval.py output files')
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    out = Path(args.out)
    (out / 'data').mkdir(parents=True, exist_ok=True)
    jobs, seen = [], set()
    for f in args.runs:
        through = 'rooms' in json.load(open(f))['rows'][0]
        for r in json.load(open(f))['rows']:
            key = (r['level'], r.get('rep', 0))
            if key in seen:  # the same run in two files (e.g. a rerun): keep the first
                continue
            seen.add(key)
            jobs.append((r, through))
    with mp.get_context('fork').Pool(args.workers, maxtasksperchild=4) as pool:
        res = pool.map(convert, jobs, chunksize=1)
    summary = []
    for r in res:
        np.savez_compressed(out / 'data' / f"iter0_{r['level']}_r{r['rep']}.npz", **r['record'])
        summary.append({k: r[k] for k in ('level', 'rep', 'ok', 'n_dec', 'n_pos')} |
                       {k: r['record'][k] for k in ('goal', 'died', 'rooms', 'progress')})
        if not r['ok']:
            print('MISMATCH', summary[-1], flush=True)
    (out / 'results.json').write_text(json.dumps({'config': CFG, 'source': args.runs, 'teacher': 'astar (K + stall_exits)',
                                                  'buttons': 10}, indent=1))
    (out / 'collect_summary.json').write_text(json.dumps(summary, indent=1))
    print(f"{len(res)} runs, {sum(r['n_dec'] for r in res)} decisions, {sum(not r['ok'] for r in res)} mismatches -> {out}")


if __name__ == '__main__':
    main()
