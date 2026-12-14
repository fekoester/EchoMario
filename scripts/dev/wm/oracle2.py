#!/usr/bin/env python
"""The oracle with everything SMW needs (2026-12-12, after the think videos; oracle_mpc.py is the old one, kept for
reproducing oracle_p24). Same model-predictive control with the real game as its model (every candidate plan is
played in a copy of the emulator), plus:
  - buttons: all 19 of FULL_ACTION_NAMES (the old 10 + UP+B / RIGHT+UP+B / LEFT+UP+B to leave water, LEFT+run,
    LEFT+run+B, spin jump A / RIGHT+A / RIGHT+run+A, and Y alone for grabbing / throwing / fireballs);
  - candidates: the shifted best plan, 8 mutations, every button held, sticky random plans; mutations and sticky
    segments can now switch to any button (the 11 rare ones at weight --rare each vs 1 for the 8 movement buttons);
    door plans (stall mode): when a door tile (Map16 0x01F / 0x020) is within 12 columns, plans that move towards it
    for k decisions (walk, run, jump or running jump), stop 2 decisions and then hold up; also 'move k, then down'
    plans for pipes;
  - value: (1 - dead) * ground - 20 * dead + 5 * goal, an exit (door / pipe) not taken before in the episode (no
    reward for going back and forth through the same door, 2026-12-12) counts --exit-value tiles (+5) or, when
    Mario has made no progress for --stall-exit steps, --stall-exit-value tiles (+30): a door is taken when the way
    right is blocked (taking every exit at once sends Mario into bonus rooms and back; seen with the A* teacher);
  - stall mode (no new x for --stall-exit steps): surviving plans also get --stall-explore per tile they take Mario
    away from here and --stall-noise, and an episode ends only after --stagnation (900, env default 300) steps
    without new x (the old oracle ended 87 of 128 held-out episodes stuck);
  - episodes report the goal, the rooms passed and the progress (room 0's x progress; 1.0 only with the goal once
    a room was left).
Optional: --think DIR keeps per decision the chosen plan, all candidates' outcomes and the real futures of the
chosen and next best plans (think_video.py format); --from-rec PKL --from-decision D starts from a recorded
episode's decision D (capability tests).

    PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python scripts/dev/wm/oracle2.py --workers 14 --out runs/smw/wm_f0/oracle2_f0.json
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_objects import WIDE_C0, WIDE_R0, extract  # noqa: E402

from echomario.envs.smw_env import FULL_ACTION_NAMES, SMWEnv, grid_kwargs  # noqa: E402

warnings.filterwarnings('ignore')
PLAN, DECIDE, MOVE = 30, 4, 8
A = {n: i for i, n in enumerate(FULL_ACTION_NAMES)}
N_FULL = len(FULL_ACTION_NAMES)
DOOR_TILES = (0x01F, 0x020)
CFG: dict = {}


def mario_xy(env: SMWEnv) -> np.ndarray:
    w = env._wram()
    return np.array([int(w[0x94]) | int(w[0x95]) << 8, int(w[0x96]) | int(w[0x97]) << 8], np.float32)


def door_key(env: SMWEnv) -> tuple:
    """Which door / pipe Mario is at: the room (its layer-1 data pointer, RAM 0x65-0x67; 0x010B stays the same in
    every room of vanilla SMW) and Mario's position (px)."""
    w = env._wram()
    return (int(w[0x65]) | int(w[0x66]) << 8 | int(w[0x67]) << 16, *(int(v) for v in mario_xy(env)))


def door_used(key, used: list) -> bool:
    """The same door as one already taken: same room, within 48 px (Mario enters a door a few px apart)."""
    return key is not None and any(k[0] == key[0] and abs(k[1] - key[1]) <= 48 and abs(k[2] - key[2]) <= 48
                                   for k in used)


def rollout(env: SMWEnv, plan: np.ndarray, path: bool = False):
    """Plays a plan from here in the real game (state restored) -> status (0 alive, 1 dead, 2 goal / left the level,
    3 exit through a door or pipe), ground (tiles), how far Mario got from here (tiles) and the exit's door_key (None
    without exit); path=True instead also Mario's movement (px) and death per decision."""
    state, max0, xy0 = env.get_sim_state(), env.track.max_x, mario_xy(env)
    status, mv, dead, far, key = 0, [], [], 0.0, None
    env.through_exits = False
    for k in range(PLAN):
        for _ in range(DECIDE):
            env.emulate(int(plan[k]))
            _o, _r, _te, _tr, info = env._after_step(compute_obs=False)
            far = max(far, float(np.abs(mario_xy(env) - xy0).sum()) / 16)
            if info['died']:
                status = 1
            elif info['exit']:
                status, key = 3, door_key(env)
            elif info['reached_goal'] or info['left_level']:
                status = 2
            if status:
                break
        if path:
            mv.append(mario_xy(env) - xy0)
            dead.append(float(status == 1))
        if status:
            break
    gain = (env.track.max_x - max0) / 16
    env.set_sim_state(state)
    env.through_exits = True
    if not path:
        return status, gain, far, key
    while len(mv) < PLAN:
        mv.append(mv[-1] if mv else np.zeros(2, np.float32))
        dead.append(0.0)
    return status, gain, np.asarray(mv, np.float32), np.asarray(dead, np.float32), far


def rand_buttons(rng, n, rare: float) -> np.ndarray:
    p = np.r_[np.ones(MOVE), np.full(N_FULL - MOVE, rare)]
    return rng.choice(N_FULL, size=n, p=p / p.sum()).astype(np.uint8)


def sticky(rng, rare: float) -> np.ndarray:
    p = np.empty(PLAN, np.uint8)
    seg = rand_buttons(rng, PLAN, rare)
    p[0] = seg[0]
    for k in range(1, PLAN):
        p[k] = p[k - 1] if rng.random() < 0.7 else seg[k]
    return p


def door_plans(env: SMWEnv, stalled: bool) -> list[np.ndarray]:
    """Stall mode only (that is when an exit is worth the most): plans that go to a door within 12 columns - walk, run,
    jump or running jump for k decisions (k = 1 .. what covers the distance at walking speed), stop 2 decisions, then
    hold up (ChocolateIsland2's door is only reached by a running jump back over a hole: 5 x LEFT+run+B, then UP) -
    and 'move k, then down' plans for pipes."""
    if not stalled:
        return []
    t = np.asarray(extract(env, wide=True)['tiles_wide'])
    cols = sorted({int(c) for c in np.nonzero(np.isin(t[WIDE_R0 - 3:WIDE_R0 + 2], DOOR_TILES))[1]})
    out = []
    for c in cols:
        dx = c - WIDE_C0
        if abs(dx) > 12:
            continue
        if dx == 0:
            out.append(np.r_[np.zeros(2), np.full(PLAN - 2, A['up'])].astype(np.uint8))
            continue
        side = 'right' if dx > 0 else 'left'
        for mv in (side, f'{side}_run', f'{side}_jump', f'{side}_run_jump'):
            for k in range(1, min(16, round(abs(dx) * 16 / 10) + 3)):
                out.append(np.r_[np.full(k, A[mv]), np.zeros(2), np.full(PLAN - k - 2, A['up'])].astype(np.uint8))
    for mv in (A['right'], A['left']):
        for k in (0, 2, 4, 6, 8):
            out.append(np.r_[np.full(k, mv), np.zeros(1), np.full(PLAN - k - 1, A['down'])].astype(np.uint8))
    return out


def candidates(env: SMWEnv, prev: np.ndarray, rng, job: dict, stalled: bool) -> list[np.ndarray]:
    shifted = np.r_[prev[1:], prev[-1:]].astype(np.uint8)
    cand = [shifted]
    for _ in range(job['n_mut']):
        cand.append(np.where(rng.random(PLAN) < 0.2, rand_buttons(rng, PLAN, job['rare']), shifted).astype(np.uint8))
    cand += [np.full(PLAN, a, np.uint8) for a in range(N_FULL)]
    while len(cand) < job['plans']:
        cand.append(sticky(rng, job['rare']))
    if job['door_plans']:
        cand += door_plans(env, stalled)
    return cand


def value(res, stalled: bool, job: dict, rng, used: list = ()) -> np.ndarray:
    """Ground x survival - 20 x death + 5 x goal + exit value (only for a door / pipe not taken before in this
    episode: with a value for every pass the oracle went in and out of the same door, 41 and 47 times in DonutPlains3
    - reward hacking; now going back through a door is worth nothing extra); in stall mode (no new x for --stall-exit steps) exits are
    worth more, surviving plans get --stall-explore x how far (tiles, |dx| + |dy|, capped 12) they take Mario from
    here (up a vine, back to a door, out of a pit) and noise (--stall-noise tiles) so that he tries different ways."""
    st = np.array([r[0] for r in res])
    g = np.array([r[1] for r in res], np.float32)
    ex = job['stall_exit_value'] if stalled else job['exit_value']
    new = np.array([r[0] == 3 and not door_used(r[3], used) for r in res])
    v = (st != 1) * g - 20.0 * (st == 1) + 5.0 * (st == 2) + ex * new
    if stalled:
        far = np.minimum(np.array([r[2] for r in res], np.float32), 12.0)
        v = v + (st != 1) * (job['stall_explore'] * far + rng.normal(0, job['stall_noise'], len(v)))
    return v.astype(np.float32)


def start_env(job: dict) -> tuple[SMWEnv, dict]:
    env = SMWEnv(job['level'], max_steps=job['max_steps'], **grid_kwargs(CFG))
    env.through_exits = True
    _obs, info = env.reset()
    env.set_render(False)
    for _ in range(job['noop']):
        _obs, _r, _te, _tr, info = env.step(0)
    for b in job.get('prefix', []):  # replay a recorded episode up to a decision (capability tests)
        for _ in range(DECIDE):
            _obs, _r, _te, _tr, info = env.step(int(b))
    if job.get('prefix'):
        env.track.steps = env.track.since_progress = 0
    env.stagnation_steps = job.get('stagnation', env.stagnation_steps)
    return env, info


def episode(job: dict) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(job['seed'])
    env, info = start_env(job)
    prev = np.zeros(PLAN, np.uint8)
    done, steps, decs, n_exit_taken, used = False, 0, [], 0, []
    while not done:
        stalled = env.track.since_progress >= job['stall_exit']
        cand = candidates(env, prev, rng, job, stalled)
        res = [rollout(env, c) for c in cand]
        val = value(res, stalled, job, rng, used)
        b = int(np.argmax(val))
        if job.get('think'):
            order = np.argsort(-val, kind='stable')
            idx = [b] + [int(i) for i in order[1:] if not np.array_equal(cand[i], cand[b])][:3]
            paths = [rollout(env, cand[i], path=True) for i in idx]
            decs.append({'plan': cand[b].copy(), 'button': int(cand[b][0]), 'val': val,
                         'pd': np.array([r[0] == 1 for r in res], np.float32),
                         'gain': np.array([r[1] for r in res], np.float32), 'idx': idx,
                         'move': np.stack([q[2] for q in paths]), 'pdead': np.stack([q[3] for q in paths]),
                         'stalled': stalled})
        n_exit_taken += int(res[b][0] == 3)
        prev = cand[b]
        for _ in range(DECIDE):
            room = info.get('room', 0)
            key = door_key(env)
            _obs, _r, te, tr, info = env.step(int(prev[0]))
            steps += 1
            if info.get('room', 0) != room:  # went through a door / pipe: it is worth nothing extra from now on
                used.append(key)
            if te or tr:
                done = True
                break
    env.close()
    out = {k: v for k, v in job.items() if k not in ('prefix', 'think')}
    out.update({'progress': float(info['progress']), 'goal': bool(info['reached_goal']), 'died': bool(info['died']),
                'rooms': int(info['room']), 'doors_taken': len(used), 'steps': steps, 'decisions': len(decs) if decs else None,
                'stagnated': bool(info.get('stagnated')), 'seconds': round(time.perf_counter() - t0, 1)})
    if job.get('think'):
        p = Path(job['think']) / f"{job['level']}_{job['noop']}_oracle2.pkl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, 'wb') as fh:
            pickle.dump({'agent': 'oracle', 'level': job['level'], 'noop': job['noop'], 'max_steps': job['max_steps'],
                         'prefix': job.get('prefix', []),
                         'summary': {k: out[k] for k in ('progress', 'goal', 'died', 'steps')}, 'decisions': decs}, fh)
    return out


def init(cfg: dict) -> None:
    CFG.update(cfg)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--folds', default='', help='several folds in one worker pool, e.g. 0,1,2,3 (fold order kept, so '
                   'the first fold finishes first); the output is written after every episode and resumed from')
    p.add_argument('--workers', type=int, default=14)
    p.add_argument('--plans', type=int, default=40, help='shifted + mutations + 19 held buttons + sticky up to this')
    p.add_argument('--mutations', type=int, default=8)
    p.add_argument('--rare', type=float, default=0.15, help='weight of each of the 11 non-movement buttons')
    p.add_argument('--no-door-plans', action='store_true')
    p.add_argument('--exit-value', type=float, default=5.0)
    p.add_argument('--stall-exit', type=int, default=120, help='steps without progress after which exits are worth '
                   '--stall-exit-value')
    p.add_argument('--stall-exit-value', type=float, default=30.0)
    p.add_argument('--stall-explore', type=float, default=0.5, help='stall mode: value per tile Mario gets away')
    p.add_argument('--stall-noise', type=float, default=2.0)
    p.add_argument('--stagnation', type=int, default=900, help='steps without new x that end an episode (env: 300)')
    p.add_argument('--starts', default='0,20')
    p.add_argument('--parts', default='test')
    p.add_argument('--levels', default='', help='only these levels (comma-separated)')
    p.add_argument('--max-steps', type=int, default=7200, help='steps (2 frames); the level timer kills Mario before')
    p.add_argument('--from-rec', default='')
    p.add_argument('--from-decision', type=int, default=0)
    p.add_argument('--think', default='')
    p.add_argument('--out', default='')
    a = p.parse_args()
    base = Path(a.base)
    cfg = json.loads((base / 'results.json').read_text())['config']
    common = {'max_steps': a.max_steps, 'plans': a.plans, 'n_mut': a.mutations, 'rare': a.rare,
              'door_plans': not a.no_door_plans, 'exit_value': a.exit_value, 'stall_exit': a.stall_exit,
              'stall_exit_value': a.stall_exit_value, 'stall_explore': a.stall_explore, 'stall_noise': a.stall_noise,
              'stagnation': a.stagnation, 'think': a.think}
    jobs = []
    if a.from_rec:
        r = pickle.load(open(a.from_rec, 'rb'))
        prefix = [d['button'] for d in r['decisions'][:a.from_decision]]
        jobs.append({'level': r['level'], 'noop': r['noop'], 'part': 'test', 'seed': 0, 'prefix': prefix,
                     'from': f'{Path(a.from_rec).name}@{a.from_decision}', **common})
    else:
        m = np.load(base / 'student' / 'meta.npz')
        fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
        keep = set(a.levels.split(',')) if a.levels else None
        for fold in ([int(x) for x in a.folds.split(',')] if a.folds else [a.fold]):
            for lv, f in sorted(fold_of.items()):
                part = 'test' if f == fold else 'train'
                if part in a.parts.split(',') and (keep is None or lv in keep):
                    for n in a.starts.split(','):
                        jobs.append({'level': lv, 'noop': int(n), 'part': part, 'fold': fold, 'seed': len(jobs),
                                     **common})
    out = Path(a.out or f'runs/smw/wm_f0/oracle2_f{a.fold}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out.read_text()) if out.exists() else []
    have = {(r['level'], r['noop'], r.get('fold')) for r in rows}
    jobs = [j for j in jobs if (j['level'], j['noop'], j.get('fold')) not in have]
    print(f'{len(rows)} episodes done before; {len(jobs)} episodes on {min(a.workers, len(jobs))} workers, {a.plans} plans + door plans, '
          f'{N_FULL} buttons (real game)', flush=True)
    with mp.get_context('fork').Pool(min(a.workers, len(jobs)), initializer=init, initargs=(cfg,),
                                     maxtasksperchild=2) as pool:
        for r in pool.imap_unordered(episode, jobs):
            rows.append(r)
            print(time.strftime('%H:%M:%S ') + f"{len(rows):3d} f{r.get('fold', '-')} {r['level']:18s} {r['noop']:3d} prog "
                  f"{r['progress']:.2f} goal {int(r['goal'])} died {int(r['died'])} rooms {r['rooms']}"
                  f"{' stagnated' if r['stagnated'] else ''} | {r['steps']} steps, {r['seconds']:.0f} s", flush=True)
            out.write_text(json.dumps(rows, indent=1))
    print(f"oracle2: prog {np.mean([x['progress'] for x in rows]):.3f} goal {np.mean([x['goal'] for x in rows]):.3f} "
          f"died {np.mean([x['died'] for x in rows]):.3f} rooms {np.mean([x['rooms'] for x in rows]):.2f} "
          f"(n {len(rows)}) -> {out}", flush=True)


if __name__ == '__main__':
    main()
