#!/usr/bin/env python
"""Episodes for a player that runs in another process / venv (smw_wm_play.py: the world model on the GPU in
~/venvs/rocm; the emulator here in .venv). Connects to the player's multiprocessing Listener, then loops:

  receive a job (dict) or None (stop)
  optionally replay a teacher run to a start step (job 'src', 'start'); then send ('init', packed frames) with
      the decision frames seen so far (up to 29, oldest first), so the player can fill its context
  at every decision send ('obs', packed frame, outcome, steps since progress) and receive the player's plan (30 buttons) or a button;
      the first button is held for 4 steps. outcome: real (status, ground in tiles) of the chosen plan at the
      previous recorded branch point, else None (the player uses it to check its predictions)
  at the end send ('end', summary)

Job 'deaths' (output path): the emulator state, the extracted objects and the played plan of the last 12 decisions
are kept; if the episode ends in death they are pickled to that path (scripts/dev/wm/death_audit.py replays them).
These states come from the ROM: never commit them.

Job 'hybrid' (n candidates; scripts/dev/wm/hybrid_play.sh): at every decision this process draws the n candidate plans
itself (the planner's scheme: the previous chosen plan shifted, 8 mutations of it, the 10 buttons held, sticky random
plans), plays every one in a copy of the real game and sends them with their real outcomes (status, ground) along with
the frame; the player judges them with the model, mixes model and real judgement as its mode says and answers with the
chosen plan.

Job 'mutate' (seed): play a mutated copy of the level (pits, walls, steps, enemies; training levels only).

Recording (job 'record': output path): every 2nd decision the chosen plan and 7 sticky random plans are played from
the current state in a copy of the game (smw_wm_collect.Recorder, same file format as smw_wm_collect.py), so the world
model can be trained on the states the planner reaches and on the plans it picks (on-policy data).

The episode protocol is smw_transformer_eval.py's: through doors and pipes, stagnation after 300 steps without
progress.

    .venv/bin/python scripts/smw_wm_env_server.py <port> <authkey hex> <config json path>
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import deque  # noqa: E402
from multiprocessing.connection import Client  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_objects import extract  # noqa: E402
from smw_wm_collect import BRANCH_EVERY, CTX, N_PLANS, PLAN, Recorder, pack, sticky_plan  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

warnings.filterwarnings('ignore')
DECIDE = 4


def audit(env: SMWEnv, plan: np.ndarray) -> tuple[int, float]:
    """Plays the whole chosen plan in the real game from here (state restored afterwards) -> (status 0 alive / 1 dead /
    2 goal-or-exit, ground gained in tiles), to compare with what the world model predicted for it."""
    state, max0, status = env.get_sim_state(), env.track.max_x, 0
    env.through_exits = False
    for k in range(PLAN):
        for _ in range(DECIDE):
            env.emulate(int(plan[k]))
            _o, _r, _te, _tr, info = env._after_step(compute_obs=False)
            if info['died']:
                status = 1
            elif info['reached_goal'] or info['exit'] or info['left_level']:
                status = 2
            if status:
                break
        if status:
            break
    gain = (env.track.max_x - max0) / 16
    env.set_sim_state(state)
    env.through_exits = True
    return status, gain


def hybrid_cands(rng, prev: np.ndarray, n: int, n_act: int = 10, move: int = 8) -> np.ndarray:
    """n candidate plans (n, PLAN) as smw_wm_play.ObjPlanner.plan draws them: shifted previous plan, 8 mutations of
    it (each decision re-drawn with p 0.2), every button held, sticky random plans (first button any button with p
    0.15, then each decision keeps the previous button with p 0.7)."""
    sh = np.r_[prev[1:], prev[-1:]].astype(np.int64)
    mut = np.where(rng.random((8, PLAN)) < 0.2, rng.integers(0, move, (8, PLAN)), sh)
    const = np.repeat(np.arange(n_act)[:, None], PLAN, 1)
    k = n - 1 - 8 - n_act
    st = rng.integers(0, move, (k, PLAN))
    st[:, 0] = np.where(rng.random(k) < 0.15, rng.integers(0, n_act, k), st[:, 0])
    keep = rng.random((k, PLAN)) < 0.7
    for j in range(1, PLAN):
        st[:, j] = np.where(keep[:, j], st[:, j - 1], st[:, j])
    return np.concatenate([sh[None], mut, const, st]).astype(np.uint8)


def main() -> None:
    port, key, cfg_path = sys.argv[1:4]
    cfg = json.loads(open(cfg_path).read())['config']
    conn = Client(('127.0.0.1', int(port)), authkey=bytes.fromhex(key))
    while True:
        job = conn.recv()
        if job is None:
            break
        t0 = time.perf_counter()
        rng = np.random.default_rng(job.get('seed', 0))
        rec = Recorder() if job.get('record') else None
        env = SMWEnv(job['level'], max_steps=job['max_steps'], **grid_kwargs(cfg))
        if rec is not None and job.get('objects'):  # object world model data: objects of every frame and plan step
            rec.env = env
        env.through_exits = True
        obs, info = env.reset(options={'mutate': job['mutate']}) if job.get('mutate') is not None else env.reset()
        env.set_render(False)
        noop, prefix = job['noop'], []
        if job.get('src'):  # start from a step of a teacher run: replay its start delay and actions
            z = np.load(job['src'])
            env.through_exits = bool(z['through_exits'])
            noop, prefix = int(z['noop']), z['actions'][:job['start']].tolist()
        for _ in range(noop):
            obs, *_ = env.step(0)
        ctx_frames, ctx_idx = [], []  # decision frames (packed) / their recorder indices
        for t, a in enumerate(prefix):
            if t % DECIDE == 0:
                o = np.asarray(obs, np.float32)
                ctx_frames.append(pack(o))
                if rec is not None:
                    ctx_idx.append(rec.frame(o))
            obs, _r, te, tr, info = env.step(int(a))
            if te or tr:
                break
        env.through_exits = True
        env.track.steps = env.track.since_progress = 0
        if ctx_frames:
            conn.send(('init', ctx_frames[-(CTX - 1):]))
        done, steps, d, outcome = False, 0, 0, None
        prev_plan = np.zeros(PLAN, np.uint8)
        t_real = 0.0
        ring = deque(maxlen=12) if job.get('deaths') or job.get('snaps') else None  # last decisions (job 'deaths')
        snaps = []  # job 'snaps': every 25th decision (at most 20): state, objects, the 8 decisions before
        while not done:
            o = np.asarray(obs, np.float32)
            msg = ('obs', pack(o), outcome, int(env.track.since_progress))
            if job.get('objects'):  # object world model: every object of the scene (smw_objects.py)
                msg = (*msg, extract(env, wide=bool(job.get('wide'))))
            if job.get('hybrid'):  # candidates + their real outcomes (status, ground)
                tr0 = time.perf_counter()
                cands = hybrid_cands(rng, prev_plan, int(job['hybrid']))
                real = np.asarray([audit(env, c) for c in cands], np.float32)
                t_real += time.perf_counter() - tr0
                msg = (*msg, cands, real)
            if ring is not None:
                ring.append({'d': d, 'sim': env.get_sim_state(), 'objs': msg[4] if len(msg) > 4 else None,
                             'progress': float(info.get('progress', 0.0)) if isinstance(info, dict) else 0.0})
                if job.get('snaps') and d % 25 == 12 and len(snaps) < 20:
                    snaps.append({'d': d, 'sim': ring[-1]['sim'], 'objs': ring[-1]['objs'],
                                  'hist': [r['objs'] for r in list(ring)[-9:-1]]})
            conn.send(msg)
            outcome = None
            msg = conn.recv()
            plan = np.asarray(msg if isinstance(msg, list) else [msg] * PLAN, np.uint8)
            prev_plan = plan
            if ring is not None:
                ring[-1]['plan'] = plan.copy()
            if rec is not None:
                ctx_idx.append(rec.frame(o))
                if d % BRANCH_EVERY == 0:
                    env.through_exits = False
                    n0 = len(rec.status)
                    rec.branch(env, ctx_idx, [plan] + [sticky_plan(rng) for _ in range(N_PLANS - 1)], 2)
                    env.through_exits = True
                    outcome = (int(rec.status[n0][-1]), float(rec.gain[n0][-1]) / 16)
            elif job.get('audit'):
                outcome = audit(env, plan)
            d += 1
            for _ in range(DECIDE):
                obs, _r, te, tr, info = env.step(int(plan[0]))
                steps += 1
                if te or tr:
                    done = True
                    break
        env.close()
        if snaps:
            out = Path(job['snaps'])
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, 'wb') as fh:
                pickle.dump({'level': job['level'], 'noop': job['noop'], 'max_steps': job['max_steps'], 'snaps': snaps},
                            fh)
        if job.get('deaths') and ring is not None and info['died']:
            out = Path(job['deaths'])
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, 'wb') as fh:
                pickle.dump({'level': job['level'], 'noop': job['noop'], 'max_steps': job['max_steps'],
                             'decisions': d, 'progress': float(info['progress']), 'ring': list(ring)}, fh)
        n_br = 0
        if rec is not None and rec.status:
            n_br = rec.save(Path(job['record']), level=job['level'], source=Path(job.get('src') or '').name,
                            detours=0)
        conn.send(('end', {**{k: job[k] for k in ('level', 'noop', 'part')}, 'start': job.get('start', 0),
                           'progress': float(info['progress']), 'goal': bool(info['reached_goal']),
                           'died': bool(info['died']), 'rooms': int(info['room']), 'steps': steps,
                           'branches': n_br, 'seconds': round(time.perf_counter() - t0, 1),
                           **({'mode': job['mode'], 'real_seconds': round(t_real, 1)} if job.get('hybrid') else {})}))


if __name__ == '__main__':
    main()
