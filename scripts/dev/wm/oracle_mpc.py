#!/usr/bin/env python
"""Upper bound for the world-model planner: the same model-predictive control (smw_wm_play.py: candidates = the previous
best plan shifted + mutations of it + every button held + sticky random plans; value = (1 - dead) * ground - 20 * dead
+ 5 * goal at decision 30; play the first button for 4 steps, re-plan) with the REAL game as the model: every
candidate is played in a copy of the emulator (save / load). No CEM rounds. Tells whether the world model's accuracy
or the planning scheme limits play. CPU, .venv, one process per episode.

    PYTHONPATH=scripts .venv/bin/python scripts/dev/wm/oracle_mpc.py --plans 32 --workers 14

Results: runs/smw/wm_f0/oracle_p<plans>.json and a summary line per part (same protocol as smw_wm_play.py).
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_wm_collect import PLAN, sticky_plan  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

warnings.filterwarnings('ignore')
DECIDE, N_ACT, MOVE = 4, 10, 8
CFG: dict = {}


def rollout(env: SMWEnv, plan: np.ndarray) -> tuple[int, float]:
    """Plays a plan from the current state (restored afterwards) -> (status 0 alive / 1 dead / 2 goal-or-exit, ground
    gained in tiles)."""
    state = env.get_sim_state()
    max0 = env.track.max_x
    status = 0
    for k in range(PLAN):
        for _ in range(DECIDE):
            env.emulate(int(plan[k]))
            _obs, _r, _te, _tr, info = env._after_step(compute_obs=False)
            if info['died']:
                status = 1
                break
            if info['reached_goal'] or info['exit'] or info['left_level']:
                status = 2
                break
        if status:
            break
    gain = (env.track.max_x - max0) / 16
    env.set_sim_state(state)
    return status, gain


def episode(job: dict) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(job['seed'])
    env = SMWEnv(job['level'], max_steps=job['max_steps'], **grid_kwargs(CFG))
    env.through_exits = True
    _obs, info = env.reset()
    env.set_render(False)
    for _ in range(job['noop']):
        _obs, *_ = env.step(0)
    prev = np.zeros(PLAN, np.uint8)
    done, steps, n_dec, pred_dead = False, 0, 0, []
    while not done:
        shifted = np.r_[prev[1:], prev[-1:]]
        cand = [shifted]
        for _ in range(job['n_mut']):
            cand.append(np.where(rng.random(PLAN) < 0.2, rng.integers(MOVE, size=PLAN), shifted).astype(np.uint8))
        cand += [np.full(PLAN, a, np.uint8) for a in range(N_ACT)]
        while len(cand) < job['plans']:
            cand.append(sticky_plan(rng))
        env.through_exits = False
        res = [rollout(env, p) for p in cand]
        env.through_exits = True
        if job['miss'] or job['false_alarm']:  # imperfect model: flip death verdicts at random (independently per plan)
            u = rng.random(len(res))
            res = [(0 if st == 1 and u[j] < job['miss'] else 1 if st != 1 and u[j] < job['false_alarm'] else st, g)
                   for j, (st, g) in enumerate(res)]
        if job['blind'] and rng.random() < job['blind']:  # systematic error: this situation's dangers are not seen
            res = [(0 if st == 1 else st, g) for st, g in res]
        val = np.array([(st != 1) * g - 20.0 * (st == 1) + 5.0 * (st == 2) for st, g in res])
        if job['stall'] and env.track.since_progress >= job['stall']:  # stuck: random choice among the safe plans
            val = val + rng.normal(0, job['stall_noise'], len(val))
        b = int(np.argmax(val))
        prev = cand[b]
        pred_dead.append(res[b][0] == 1)
        n_dec += 1
        for _ in range(DECIDE):
            _obs, _r, te, tr, info = env.step(int(prev[0]))
            steps += 1
            if te or tr:
                done = True
                break
    env.close()
    return {**job, 'progress': float(info['progress']), 'goal': bool(info['reached_goal']), 'died': bool(info['died']),
            'rooms': int(info['room']), 'steps': steps, 'doomed_choices': float(np.mean(pred_dead)),
            'seconds': round(time.perf_counter() - t0, 1)}


def init(cfg: dict) -> None:
    CFG.update(cfg)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--workers', type=int, default=14)
    p.add_argument('--plans', type=int, default=32)
    p.add_argument('--mutations', type=int, default=8)
    p.add_argument('--starts', default='0,20')
    p.add_argument('--train-starts', default='0')
    p.add_argument('--parts', default='test,train')
    p.add_argument('--stall', type=int, default=0, help='steps without progress after which plans get random noise '
                   '(--stall-noise tiles) on their value, so a stuck player tries other safe plans')
    p.add_argument('--stall-noise', type=float, default=4.0)
    p.add_argument('--miss', type=float, default=0.0, help='imperfect-model test: a plan that dies is judged alive '
                   'with this probability')
    p.add_argument('--false-alarm', type=float, default=0.0, help='... and a plan that lives is judged dead')
    p.add_argument('--blind', type=float, default=0.0, help='imperfect-model test with correlated errors: in this '
                   'share of decisions every dying plan is judged alive')
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--out', default='')
    a = p.parse_args()
    base = Path(a.base)
    cfg = json.loads((base / 'results.json').read_text())['config']
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    jobs = []
    for lv, f in sorted(fold_of.items()):
        part = 'test' if f == a.fold else 'train'
        if part in a.parts.split(','):
            for n in (a.starts if part == 'test' else a.train_starts).split(','):
                jobs.append({'level': lv, 'noop': int(n), 'part': part, 'max_steps': a.max_steps, 'plans': a.plans,
                             'n_mut': a.mutations, 'seed': len(jobs), 'stall': a.stall,
                             'stall_noise': a.stall_noise, 'miss': a.miss, 'false_alarm': a.false_alarm,
                             'blind': a.blind})
    jobs.sort(key=lambda j: j['part'] != 'test')
    print(f'{len(jobs)} episodes on {a.workers} workers, {a.plans} candidate plans per decision (real game)', flush=True)
    rows = []
    with mp.get_context('fork').Pool(a.workers, initializer=init, initargs=(cfg,), maxtasksperchild=2) as pool:
        for r in pool.imap_unordered(episode, jobs):
            rows.append(r)
            print(time.strftime('%H:%M:%S ') + f"{len(rows):4d}/{len(jobs)} {r['part']:5s} {r['level']:18s} prog "
                  f"{r['progress']:.2f} goal {int(r['goal'])} died {int(r['died'])} | {r['steps']} steps, "
                  f"{r['seconds']} s, chosen plan dies in {r['doomed_choices']:.2f} of decisions", flush=True)
    out = Path(a.out or f'runs/smw/wm_f0/oracle_p{a.plans}.json')
    out.write_text(json.dumps(rows, indent=1))
    for part in ('test', 'train'):
        r = [x for x in rows if x['part'] == part]
        if r:
            print(f"{part}: oracle prog {np.mean([x['progress'] for x in r]):.3f} goal {np.mean([x['goal'] for x in r]):.3f}"
                  f" died {np.mean([x['died'] for x in r]):.3f} (n {len(r)})", flush=True)


if __name__ == '__main__':
    main()
