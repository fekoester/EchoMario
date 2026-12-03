"""Play whole levels with the A* teacher under a given config and compare with teacher v3's run.

   PYTHONPATH=scripts .venv/bin/python scripts/dev/astar/astar_eval.py --levels Forest1,VanillaDome3 \
       --config '{"deep_children": ["right_run", "right_run_jump", "idle", "left"]}' --workers 3 --out /tmp/a.json --reps 0,1,2

Same episode limits as the collection (2400 steps, 300 steps without progress). Plain level names only."""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')

from smw_imitation import grid_kwargs  # noqa: E402

from echomario.envs.smw_env import SMWEnv  # noqa: E402
from echomario.experts.smw_astar import AStarConfig, SMWAStar  # noqa: E402

CFG = json.load(open('runs/smw/v3_all/results.json'))['config']
FRAMES = None  # --frames DIR: picture of where each exit leads


def run(job):
    level, extra, rep = job
    if 'deep_children' in extra and extra['deep_children'] is not None:
        extra = {**extra, 'deep_children': tuple(extra['deep_children'])}
    env = SMWEnv(level, max_steps=2400, **grid_kwargs(CFG))
    env.reset()
    env.set_render(False)
    for _ in range(3 * rep):  # repeat r starts 3r steps later (idle): enemies are elsewhere, a new run
        env.step(0)
    T = SMWAStar(AStarConfig(**extra))
    t0, d, info = time.time(), 0, {}
    done = False
    actions, scores = [], []
    while not done:
        sc = T.scores(env)
        a = T.choose(sc)
        scores.append(np.round(sc, 1).tolist())
        d += 1
        if d % 25 == 0:
            m = env.mario()
            print(f'  .. {level:18s} decision {d:4d}  x {m["x"]:5d}  steps {env.track.steps:4d}/2400  '
                  f'{(time.time() - t0) / d:5.1f} s/decision  stall {T.stall_decisions}', flush=True)
        for _ in range(4):
            actions.append(int(a))
            _, _, te, tr, info = env.step(a)
            if te or tr:
                done = True
                break
    if info.get('exit') and FRAMES:  # where the door / pipe leads: play idle with the picture on, save it
        env.set_render(True)
        for _ in range(150):
            env.emulate(0)
        from PIL import Image
        Image.fromarray(np.asarray(env.render())).save(f'{FRAMES}/{level}_r{rep}_exit.png')
    return {'level': level, 'rep': rep, 'progress': round(float(info['progress']), 3), 'goal': bool(info['reached_goal']),
            'exit': bool(info.get('exit', False)), 'left_level': bool(info.get('left_level', False)),
            'died': bool(info['died']), 'decisions': d, 'sec_per_decision': round((time.time() - t0) / d, 2),
            'stall_decisions': T.stall_decisions, 'rescued': T.rescued, 'final_x': env.mario()['x'],
            'ahead_decisions': getattr(T, 'ahead_decisions', 0), 'exit_decisions': getattr(T, 'exit_decisions', 0),
            'actions': actions, 'scores': scores}


def table(rows, n):
    """Summary of the finished runs so far (A* vs teacher v3), one line per level (mean over its repeats)."""
    print(f'== {len(rows)}/{n} runs done ==', flush=True)
    print(f'   {"level":18s} {"A*":>6s} {"v3":>6s}  {"s/dec":>5s}  runs', flush=True)
    by = {}
    for r in rows:
        by.setdefault(r['level'], []).append(r)
    for lv in sorted(by):
        rs = sorted(by[lv], key=lambda r: r.get('rep', 0))
        p = sum(r['progress'] for r in rs) / len(rs)
        v3 = rs[0]['v3'] if rs[0]['v3'] is not None else float('nan')
        mark = '+' if p > v3 + 0.02 else ('-' if p < v3 - 0.02 else '=')
        ends = ' '.join(f"{r['progress']:.2f}{'g' if r['goal'] else ('x' if r.get('exit') else ('l' if r.get('left_level') else ('d' if r['died'] else 's')))}"
                        for r in rs)
        sec = sum(r['sec_per_decision'] for r in rs) / len(rs)
        print(f' {mark} {lv:18s} {p:6.3f} {v3:6.3f}  {sec:5.1f}  {ends}', flush=True)
    levels = list(by)
    a = sum(sum(r['progress'] for r in by[lv]) / len(by[lv]) for lv in levels) / len(levels)
    b = sum(by[lv][0]['v3'] or 0 for lv in levels) / len(levels)
    print(f'   mean A* {a:.3f}  v3 {b:.3f}  ({len(levels)} levels)   g goal, x exit (door/pipe), l left the level otherwise, d died, s stopped',
          flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--levels', required=True)
    p.add_argument('--config', default='{}')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--out', required=True)
    p.add_argument('--reps', default='0', help='runs per level, e.g. 0,1,2: run r starts 3r steps later')
    p.add_argument('--frames', default=None, help='save a picture of where each door / pipe exit leads')
    args = p.parse_args()
    global FRAMES
    FRAMES = args.frames
    if FRAMES:
        os.makedirs(FRAMES, exist_ok=True)
    extra = json.loads(args.config)
    v3 = {}
    for e in json.load(open('runs/smw/v3_all/collect_summary.json')):
        v3.setdefault(e['level'], e)
    levels = args.levels.split(',')
    rows = []
    with mp.get_context('fork').Pool(args.workers) as pool:
        jobs = [(lv, extra, k) for k in map(int, args.reps.split(',')) for lv in levels]
        for r in pool.imap_unordered(run, jobs):
            r['v3'] = v3.get(r['level'], {}).get('progress')
            rows.append(r)
            print(json.dumps({k: v for k, v in r.items() if k not in ('actions', 'scores')}), flush=True)
            json.dump({'config': extra, 'rows': rows}, open(args.out, 'w'), indent=1)
            table(rows, len(jobs))


if __name__ == '__main__':
    main()
