#!/usr/bin/env python
"""Student + lookahead ("thinking"): the transformer student proposes buttons, the emulator checks them.

At every decision (every 4 steps) the student ranks the buttons. Its first choice is tried in a copy of the game:
hold it for one decision, then let the student play on by itself for ``--horizon`` steps. If Mario survives
(or reaches the goal / a door), the choice is played. Otherwise the next of the student's top ``--k`` buttons is
tried the same way, and the first one that survives is played. If none survives, the one that stayed alive longest
(then: got furthest) is played. Most decisions cost one rollout, a dangerous one up to k.

The same small search runs with a fixed policy instead of the student (--policy hop: right+run+jump, then right+run
as the second choice etc.), as a control: how much comes from the student and how much from the search alone.

Protocol as smw_transformer_eval.py: the held-out levels of the fold from start delays 0 and 20, the training
levels from 0, through doors / pipes, 3600 steps. Results: <out>/<tag>.json (one row per episode) and a summary.

    PYTHONPATH=scripts .venv/bin/python scripts/smw_lookahead.py runs/smw/dagger_tf_f0/models/r4_fold0.npz \
        --k 3 --horizon 32 --workers 5 --out runs/smw/lookahead --tag r4_k3_h32
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_transformer import OBS, TransformerPolicy  # noqa: E402

from echomario.envs.smw_env import ALL_ACTION_NAMES, SMWEnv, grid_kwargs  # noqa: E402

DECIDE = 4  # steps per decision (the student's cadence)
HOP = [ALL_ACTION_NAMES.index(n) for n in ('right_run_jump', 'right_run', 'right_jump', 'right', 'idle', 'left_jump',
                                       'left', 'jump') if n in ALL_ACTION_NAMES]


class Hop:
    """Fixed button order as a stand-in student (control run): values make right+run+jump first."""

    def __init__(self):
        self.hist = None

    def reset(self):
        pass

    def observe(self, f):
        pass

    def values(self, f):
        v = np.zeros(len(ALL_ACTION_NAMES))
        for r, a in enumerate(HOP):
            v[a] = len(HOP) - r
        return v


def rollout(env: SMWEnv, pol, first: int, obs: np.ndarray, horizon: int) -> tuple[int, int, float]:
    """From the current state: hold ``first`` for one decision, then the student drives, for ``horizon`` steps.
    Returns (outcome, steps survived, x gained); outcome 2 = goal or door, 1 = alive at the horizon, 0 = died.
    The caller restores the game and the student's history."""
    x0 = env.track.max_x
    a = first
    for t in range(horizon):
        if t and t % DECIDE == 0:
            a = int(np.argmax(pol.values(obs)))
        obs, _r, te, tr, info = env.step(a)
        pol.observe(obs)
        if info['died']:
            return 0, t + 1, env.track.max_x - x0
        if info['reached_goal'] or info['exit']:
            return 2, t + 1, env.track.max_x - x0
        if te or tr:
            break
    return 1, horizon, env.track.max_x - x0


def choose(env: SMWEnv, pol, obs: np.ndarray, k: int, horizon: int, stats: dict, select: str = 'first',
           stuck: int = 30, record: dict | None = None) -> int:
    v = pol.values(obs)
    order = [int(a) for a in np.argsort(-v)[:k]]
    # 'first': play the first of the student's buttons that survives. 'best': try all k, play the one that survives
    # and gains most ground. 'stuck': 'first', but 'best' once Mario has made no progress for ``stuck`` steps.
    full = select == 'best' or (select == 'stuck' and env.track.since_progress >= stuck)
    stats['full'] = stats.get('full', 0) + int(full)
    state, through = env.get_sim_state(), env.through_exits
    hist = None if pol.hist is None else pol.hist.copy()
    env.through_exits = False  # a door in the rollout ends it (counts as good); no room change inside a rollout
    best, best_key = order[0], None
    for i, a in enumerate(order):
        out, alive, gain = rollout(env, pol, a, obs, horizon)
        if record is not None:
            record[a] = (out, alive, gain)
        env.set_sim_state(state)
        if hist is not None:
            pol.hist = hist.copy()
        stats['rollouts'] += 1
        if out >= 1 and not full:
            best, best_key = a, None
            stats['override'] += int(i > 0)
            break
        key = (out >= 1, gain, alive) if full else (alive, gain)
        if best_key is None or key > best_key:
            best, best_key = a, key
    else:
        stats['all_dead'] += int(not best_key[0]) if full else 1
        stats['override'] += int(full and best != order[0])
    env.through_exits = through
    return best


def episode(arg) -> dict:
    wpath, policy, level, noop, cfg, k, horizon, max_steps, part, select, stuck = arg
    if policy == 'hop':
        pol = Hop()
    else:
        z = np.load(wpath, allow_pickle=True)
        pol = TransformerPolicy({n[2:]: z[n] for n in z.files if n.startswith('w:')}, json.loads(str(z['kw'])))
    env = SMWEnv(level, max_steps=max_steps, **grid_kwargs(cfg))
    env.through_exits = True
    obs, info = env.reset()
    env.set_render(False)
    for _ in range(noop):
        obs, *_ = env.step(0)
    env.track.steps = env.track.since_progress = 0
    pol.reset()
    stats = {'rollouts': 0, 'override': 0, 'all_dead': 0, 'decisions': 0}
    t0, step, a = time.perf_counter(), 0, 0
    while True:
        obs = np.asarray(obs[:OBS], np.float32)
        pol.observe(obs)
        if step % DECIDE == 0:
            a = choose(env, pol, obs, k, horizon, stats, select, stuck) if k > 0 else int(np.argmax(pol.values(obs)))
            stats['decisions'] += 1
        room = env.room
        obs, _r, te, tr, info = env.step(a)
        step += 1
        if env.room != room:
            pass  # the student's history runs on across the door, as in training
        if te or tr:
            break
    env.close()
    return {'level': level, 'noop': noop, 'part': part, 'progress': float(info['progress']),
            'goal': bool(info['reached_goal']), 'died': bool(info['died']), 'rooms': env.room, 'steps': step,
            'seconds': round(time.perf_counter() - t0, 1), **stats}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights', help='transformer .npz (ignored with --policy hop)')
    p.add_argument('--policy', default='student', choices=['student', 'hop'])
    p.add_argument('--k', type=int, default=3, help='buttons tried per decision (0: no lookahead)')
    p.add_argument('--horizon', type=int, default=32, help='rollout length in steps (30 = 1 s)')
    p.add_argument('--select', default='first', choices=['first', 'stuck', 'best'],
                   help="first: first surviving button; best: try all k, most ground gained; stuck: first, best when "
                        "no progress for 1 s")
    p.add_argument('--stuck', type=int, default=30, help="steps without progress before 'stuck' tries all buttons")
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--parts', default='test,train')
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--out', default='runs/smw/lookahead')
    p.add_argument('--tag', required=True)
    a = p.parse_args()
    base, out = Path(a.base), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((base / 'results.json').read_text())['config']
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    jobs = []
    for lv in sorted(fold_of):
        part = 'test' if fold_of[lv] == a.fold else 'train'
        if part in a.parts.split(','):
            for n in ([0, 20] if part == 'test' else [0]):
                jobs.append((a.weights, a.policy, lv, n, cfg, a.k, a.horizon, a.max_steps, part, a.select, a.stuck))
    print(f'{a.tag}: {len(jobs)} episodes on {a.workers} workers (k {a.k}, horizon {a.horizon}, {a.policy}, select {a.select})', flush=True)
    rows, t0 = [], time.time()
    with mp.get_context('fork').Pool(a.workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(episode, jobs, chunksize=1):
            rows.append(r)
            print(f"  {len(rows):3d}/{len(jobs)} {r['part']:5s} {r['level']:18s} prog {r['progress']:.2f} goal "
                  f"{int(r['goal'])} died {int(r['died'])} | {r['rollouts'] / max(1, r['decisions']):.2f} rollouts "
                  f"per decision, changed {r['override']}, no way out {r['all_dead']} | {r['seconds'] / 60:.1f} min "
                  f"| run {(time.time() - t0) / 60:.0f} min", flush=True)
    (out / f'{a.tag}.json').write_text(json.dumps(rows, indent=1))
    summ = {}
    for part in a.parts.split(','):
        rs = [r for r in rows if r['part'] == part]
        summ[part] = {x: round(float(np.mean([r[x] for r in rs])), 3) for x in ('progress', 'goal', 'died')}
        summ[part]['n'] = len(rs)
        print(f"{a.tag} {part}: prog {summ[part]['progress']} goal {summ[part]['goal']} died {summ[part]['died']} "
              f"(n {len(rs)})", flush=True)
    (out / f'{a.tag}.summary.json').write_text(json.dumps({'k': a.k, 'horizon': a.horizon, 'policy': a.policy, 'select': a.select, 'stuck': a.stuck,
                                                           'weights': a.weights, **summ}, indent=1))


if __name__ == '__main__':
    main()
