#!/usr/bin/env python
"""Data for the world model (smw_world_model.py): what happens after a plan of buttons, from many game states.

A job replays one of the A* teacher's runs (--base data, iteration 0) through its level. Every 2nd decision (every
8 steps) the game is branched: 8 plans of 30 decisions (each button held 4 steps, 120 steps = 4 s) are played from
that state and the game is restored afterwards. Plan 0 is the teacher's own continuation; the others are "sticky
random" (first button uniform over all 10, then keep the previous button with probability 0.7, else a new one of the
8 movement buttons). Now and then (probability --detour per path decision) the job leaves the teacher's path: the
student (--student, + 20 % random buttons) plays up to 40 decisions from there, with the same branching, then the
path continues. So the data also covers states the teacher never reaches (near enemies, half-failed jumps).

Recorded per plan and decision k = 1..30: status (0 alive, 1 dead, 2 goal / door / pipe; absorbing), ground gained
(furthest x minus the start's, px), Mario's x and y relative to the start (px), and the frame after
k = 1, 2, 3, 4, 6, 8, 12, 16 decisions (the world model's prediction targets). The context of a branch point is the
30 frames of its trajectory at 4-step spacing (the student's input).

Frames are stored compactly and losslessly: per cell the bit pattern of the 13 binary channels (uint16; cells almost
always have at most one), the sprite speed channels as the game's integers (vx * 48, vy * 64, int8), and the 19
scalars (fp16): ~1.9 KB per frame instead of 37 KB dense float32.

Mutated levels (--mutate): instead of replaying teacher runs, each job plays a seeded variation of a training level
(smw_env.mutate_level: new pits, walls, steps and enemies) driven by the student + emulator lookahead
(smw_lookahead.choose, k 10, horizon 120, stuck 15; a random one of the student's top 3 buttons in 3 % of the
decisions), branching 8 sticky random plans every 2nd decision (kind 3). The lookahead is
only the data driver here; the world model never sees it. Endless new situations on the training levels, while the
held-out levels stay unseen.

Output: <out>/<part>/<level>~<run>_<n>.npz, see save(). Runs until --until (HH:MM) or a file <out>/STOP.

    PYTHONPATH=scripts .venv/bin/python scripts/smw_wm_collect.py --fold 0 --part train --workers 15 --until 23:00
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_transformer import CH, GRID, OBS, TransformerPolicy  # noqa: E402

from echomario.envs.smw_env import ALL_ACTION_NAMES, SMWEnv, grid_kwargs  # noqa: E402

DECIDE = 4
PLAN = 30  # decisions per plan (120 steps)
CTX = 30  # context frames (4-step spacing)
TARGET_K = (1, 2, 3, 4, 6, 8, 12, 16)  # decisions after the branch point whose frames are stored
N_PLANS = 8
BRANCH_EVERY = 2  # decisions
N_BIN = 13
BITS = (1 << np.arange(N_BIN)).astype(np.uint16)
N_ACT = len(ALL_ACTION_NAMES)
MOVE = 8  # the movement buttons (without up / down)


def pack(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """obs (OBS,) float32 -> (bit pattern per cell uint16, speeds int8 (cells, 2), scalars fp16)."""
    g = obs[:GRID].reshape(-1, CH)
    pat = (g[:, :N_BIN] > 0.5).astype(np.uint16) @ BITS
    vel = np.rint(g[:, N_BIN:] * np.array([48.0, 64.0], np.float32)).clip(-128, 127).astype(np.int8)
    return pat.astype(np.uint16), vel, obs[GRID:OBS].astype(np.float16)


def unpack(pat: np.ndarray, vel: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Inverse of pack (for checks): (n, cells) ... -> (n, OBS) float32."""
    n = len(pat)
    g = np.zeros((n, GRID // CH, CH), np.float32)
    g[..., :N_BIN] = (pat[..., None] & BITS) > 0
    g[..., N_BIN:] = vel.astype(np.float32) / np.array([48.0, 64.0], np.float32)
    return np.concatenate([g.reshape(n, GRID), sc.astype(np.float32)], 1)


UPDOWN = False  # --updown-plans (set before the worker pool forks)


def branch_plans(rng: np.random.Generator, first=None) -> list:
    """The N_PLANS plans of a branch point: `first` (the driver's own, if given) + sticky plans; with UPDOWN two of the
    sticky ones hold up resp. down for 1-6 decisions first (2026-12-11: pipe / door entries are rare in the data and
    the models foresee them with only P ~0.24)."""
    plans = ([first] if first is not None else []) + [sticky_plan(rng) for _ in range(N_PLANS - (first is not None))]
    if UPDOWN:
        for j, b in ((-1, 8), (-2, 9)):  # up, down
            p = plans[j].copy()
            p[:int(rng.integers(1, 7))] = b
            plans[j] = p
    return plans


def sticky_plan(rng: np.random.Generator) -> np.ndarray:
    p = np.empty(PLAN, np.uint8)
    p[0] = rng.integers(N_ACT) if rng.random() < 0.15 else rng.integers(MOVE)  # up / down now and then (doors, pipes)
    for k in range(1, PLAN):
        p[k] = p[k - 1] if rng.random() < 0.7 else rng.integers(MOVE)
    return p


OBJECTS = False  # --objects (set before the worker pool forks)


class Recorder:
    """Frames and branches of one job.

    Object mode (OBJECTS = True, rec.env set): every grid frame also stores the scene's objects (smw_objects.py), and
    every branch stores the objects after EVERY decision of each plan (obj_tgt), for a step-by-step object world model."""

    def __init__(self):
        self.pat, self.vel, self.sc = [], [], []
        self.ctx, self.actions, self.status, self.gain, self.dx, self.dy, self.tgt, self.kind = ([] for _ in range(8))
        self.env = None  # object mode
        self.obj: dict[str, list] = {}
        self.frame_obj, self.obj_tgt = [], []

    def obj_frame(self) -> int:
        from smw_objects import extract  # noqa: PLC0415
        for k, v in extract(self.env).items():
            self.obj.setdefault(k, []).append(v)
        return len(self.obj['mario']) - 1

    def frame(self, obs: np.ndarray, with_obj: bool = True) -> int:
        p, v, s = pack(obs)
        self.pat.append(p)
        self.vel.append(v)
        self.sc.append(s)
        if self.env is not None:
            self.frame_obj.append(self.obj_frame() if with_obj else -1)
        return len(self.pat) - 1

    def branch(self, env: SMWEnv, ctx: list[int], plans: list[np.ndarray], kind: int) -> None:
        """Plays every plan from the current state (restored after each); ctx: frame indices, oldest first."""
        state = env.get_sim_state()
        m0 = env.mario()
        x0, y0, max0 = m0['x'], m0['y'], env.track.max_x
        c = ctx[-CTX:]
        c = np.asarray([c[0]] * (CTX - len(c)) + c, np.int32)  # short history: the oldest frame repeated in front
        for plan in plans:
            st = np.zeros(PLAN, np.uint8)
            gain, dx, dy = (np.zeros(PLAN, np.int16) for _ in range(3))
            tgt = np.full(len(TARGET_K), -1, np.int32)
            otgt = np.full(PLAN, -1, np.int32)
            status, m = 0, m0
            for k in range(PLAN):
                if status == 0:
                    for _ in range(DECIDE):
                        env.emulate(int(plan[k]))
                        obs, _r, te, tr, info = env._after_step(compute_obs=False)
                        if info['died']:
                            status = 1
                            break
                        if info['reached_goal'] or info['exit'] or info['left_level']:
                            status = 2
                            break
                    m = env.mario()
                    if self.env is not None:
                        otgt[k] = self.obj_frame()  # also the frame Mario died / left in (events are visible)
                    if status == 0 and k + 1 in TARGET_K:
                        tgt[TARGET_K.index(k + 1)] = self.frame(env._obs(env._wram()), with_obj=False)
                st[k] = status
                gain[k] = np.clip(env.track.max_x - max0, -32768, 32767)
                dx[k] = np.clip(m['x'] - x0, -32768, 32767)
                dy[k] = np.clip(m['y'] - y0, -32768, 32767)
            env.set_sim_state(state)
            self.ctx.append(c)
            self.actions.append(plan)
            self.status.append(st)
            self.gain.append(gain)
            self.dx.append(dx)
            self.dy.append(dy)
            self.tgt.append(tgt)
            self.kind.append(kind)
            self.obj_tgt.append(otgt)

    def _obj_arrays(self) -> dict:
        if self.env is None or not self.obj:
            return {}
        out = {f'obj_{k}': np.stack(v) for k, v in self.obj.items()}
        out['obj_mario'] = out['obj_mario'].astype(np.float16)
        out['frame_obj'] = np.asarray(self.frame_obj, np.int32)
        out['obj_tgt'] = np.asarray(self.obj_tgt, np.int32)
        return out

    def save(self, path: Path, **meta) -> int:
        np.savez_compressed(
            path, pat=np.asarray(self.pat, np.uint16), vel=np.asarray(self.vel, np.int8), sc=np.asarray(self.sc, np.float16),
            ctx=np.asarray(self.ctx, np.int32), actions=np.asarray(self.actions, np.uint8),
            status=np.asarray(self.status, np.uint8), gain=np.asarray(self.gain, np.int16),
            dx=np.asarray(self.dx, np.int16), dy=np.asarray(self.dy, np.int16), tgt=np.asarray(self.tgt, np.int32),
            kind=np.asarray(self.kind, np.uint8), **self._obj_arrays(), **meta)
        return len(self.actions)


def job(arg):
    src, cfg, wpath, detour_p, seed, out_path = arg
    rng = np.random.default_rng(seed)
    z = np.load(src)
    level, acts = str(z['level']), z['actions'].astype(np.int64)
    zz = np.load(wpath, allow_pickle=True)
    pol = TransformerPolicy({n[2:]: zz[n] for n in zz.files if n.startswith('w:')}, json.loads(str(zz['kw'])))
    env = SMWEnv(level, max_steps=10 ** 7, stagnation_steps=10 ** 7, **grid_kwargs(cfg))
    env.through_exits = bool(z['through_exits'])
    obs, info = env.reset()
    env.set_render(False)
    for _ in range(int(z['noop'])):
        obs, *_ = env.step(0)
    pol.reset()
    rec = Recorder()
    rec.env = env if OBJECTS else None
    t0 = time.perf_counter()
    path_ctx: list[int] = []
    n_detours = 0
    for t, a in enumerate(acts):
        obs = np.asarray(obs[:OBS], np.float32)
        pol.observe(obs)
        if t % DECIDE == 0:
            d = t // DECIDE
            path_ctx.append(rec.frame(obs))
            if d % BRANCH_EVERY == 0:
                own = np.asarray([acts[min(t + DECIDE * k, len(acts) - 1)] for k in range(PLAN)], np.uint8)
                through = env.through_exits
                env.through_exits = False  # a door inside a plan ends it (status 2)
                rec.branch(env, path_ctx, branch_plans(rng, own), 0)
                env.through_exits = through
            if rng.random() < detour_p:
                n_detours += 1
                detour(env, pol, rec, list(path_ctx), obs, rng)
        obs, _r, te, tr, info = env.step(int(a))
        if te or tr:
            break
    env.close()
    n = rec.save(out_path, level=level, source=Path(src).name, detours=n_detours)
    return {'name': out_path.name, 'level': level, 'branches': n, 'frames': len(rec.pat), 'detours': n_detours,
            'minutes': round((time.perf_counter() - t0) / 60, 1)}


def job_mutated(arg):
    level, mutate, noop, cfg, wpath, seed, out_path, *rest = arg
    enemies = rest[0] if rest else None
    from smw_lookahead import choose  # noqa: PLC0415
    rng = np.random.default_rng(seed)
    zz = np.load(wpath, allow_pickle=True)
    pol = TransformerPolicy({n[2:]: zz[n] for n in zz.files if n.startswith('w:')}, json.loads(str(zz['kw'])))
    env = SMWEnv(level, max_steps=3600, **grid_kwargs(cfg))
    env.through_exits = True
    obs, info = env.reset(options={'mutate': mutate, **({'mutate_enemies': enemies, 'mutate_spawns': 3.0} if enemies
                                                        else {})})
    env.set_render(False)
    for _ in range(noop):
        obs, *_ = env.step(0)
    env.track.steps = env.track.since_progress = 0
    pol.reset()
    rec = Recorder()
    rec.env = env if OBJECTS else None
    t0 = time.perf_counter()
    ctx: list[int] = []
    stats = {'rollouts': 0, 'override': 0, 'all_dead': 0}
    a, t = 0, 0
    while True:
        obs = np.asarray(obs[:OBS], np.float32)
        pol.observe(obs)
        if t % DECIDE == 0:
            ctx.append(rec.frame(obs))
            if (t // DECIDE) % BRANCH_EVERY == 0:
                env.through_exits = False
                rec.branch(env, ctx, branch_plans(rng), 3)
                env.through_exits = True
            if rng.random() < 0.03:
                a = int(rng.choice(np.argsort(-pol.values(obs))[:3]))
            else:
                a = choose(env, pol, obs, 10, 120, stats, 'stuck', 15)
        obs, _r, te, tr, info = env.step(a)
        t += 1
        if te or tr:
            break
    env.close()
    n = rec.save(out_path, level=level, source=f'mutate{mutate}', detours=0)
    return {'name': out_path.name, 'level': f'{level}/m{mutate}', 'branches': n, 'frames': len(rec.pat),
            'detours': 0, 'progress': float(info['progress']), 'minutes': round((time.perf_counter() - t0) / 60, 1)}


def detour(env: SMWEnv, pol, rec: Recorder, ctx: list[int], obs: np.ndarray, rng: np.random.Generator) -> None:
    """The student (+ 20 % random buttons) plays up to 40 decisions from here, branching every 2nd decision; then the
    game and the student's history are restored."""
    state, hist, through = env.get_sim_state(), pol.hist.copy(), env.through_exits
    env.through_exits = False
    a = 0
    for t in range(40 * DECIDE):
        if t % DECIDE == 0:
            if t:
                ctx.append(rec.frame(obs))
                if (t // DECIDE) % BRANCH_EVERY == 0:
                    rec.branch(env, ctx, branch_plans(rng), 1)
            v = pol.values(obs)
            a = int(np.argmax(v)) if rng.random() > 0.2 else int(rng.integers(MOVE))
        obs, _r, te, tr, info = env.step(a)
        obs = np.asarray(obs[:OBS], np.float32)
        pol.observe(obs)
        if te or tr or info['died']:
            break
    env.set_sim_state(state)
    pol.hist = hist
    env.through_exits = through


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--student', default='runs/smw/expert_f0/models/r4ei2_fold0.npz')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--part', default='train', choices=['train', 'test'], help='training or held-out levels of the fold')
    p.add_argument('--out', default='runs/smw/wm_f0')
    p.add_argument('--workers', type=int, default=15)
    p.add_argument('--detour', type=float, default=0.04, help='probability per path decision of a student detour')
    p.add_argument('--max-jobs', type=int, default=0, help='0: no limit (sources are cycled)')
    p.add_argument('--mutate', action='store_true', help='seeded variations of the training levels, lookahead driver')
    p.add_argument('--updown-plans', action='store_true', help='two of the 8 plans of every branch point hold up / down '
                   'for 1-6 decisions first (pipe and door entries)')
    p.add_argument('--mutate-sprites', default='', help='--mutate: draw the spawned sprites from the usable ones of '
                   'this sprite_probe.py json (the game\'s whole catalogue) instead of 6 common enemies')
    p.add_argument('--until', default='23:59')
    p.add_argument('--objects', action='store_true', help='also record every object of the scene (smw_objects.py) and '
                   'the objects after every decision of every plan (object world model)')
    a = p.parse_args()
    enemies = None
    if a.mutate_sprites:  # usable sprites minus those that end or take over the episode (goal tape, boss scenes, ...)
        skip = {0x7B, 0xA0, 0xC5, 0xA9, 0x29, 0xB9, 0xC6, 0xC8}
        enemies = [r['num'] for r in json.load(open(a.mutate_sprites)) if r['usable'] and r['num'] not in skip]
        print(f'mutation sprites: {len(enemies)} of the game\'s sprite numbers', flush=True)
    global OBJECTS, UPDOWN
    OBJECTS, UPDOWN = a.objects, a.updown_plans
    base, out = Path(a.base), Path(a.out)
    assert not (a.mutate and a.part == 'test'), 'mutated held-out levels would leak them into training'
    cfg = json.loads((base / 'results.json').read_text())['config']
    (out / a.part).mkdir(parents=True, exist_ok=True)
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    srcs = []
    for f in sorted((base / 'data').glob('iter0_*.npz')):
        z = np.load(f)
        held = fold_of[str(z['level'])] == a.fold
        if held == (a.part == 'test') and len(z['prefix']) == 0 and int(z['mutate']) < 0 \
                and not float(np.nan_to_num(z['end_fraction'])) and len(z['actions']) > 8:
            srcs.append(str(f))
    now = dt.datetime.now()
    hh, mm = map(int, a.until.split(':'))
    stop_at = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if stop_at <= now:
        stop_at += dt.timedelta(days=1)
    print(f'{len(srcs)} teacher runs on the {a.part} levels of fold {a.fold}; until {stop_at:%a %H:%M}', flush=True)
    rng = np.random.default_rng(int(time.time()))
    run_id = int(time.time()) % 10 ** 6
    order: list[str] = []

    train_levels = sorted({lv for lv, f in fold_of.items() if f != a.fold})

    def make_job(i: int):
        if a.mutate:
            lv = train_levels[int(rng.integers(len(train_levels)))]
            return (lv, int(rng.integers(1 << 20)), int(rng.integers(0, 41)), cfg, a.student, int(rng.integers(1 << 30)),
                    out / a.part / f'{lv}~mut{run_id}_{i}.npz', enemies)
        if not order:
            order.extend(rng.permutation(srcs).tolist())
        src = order.pop()
        lv = str(np.load(src)['level'])
        return (src, cfg, a.student, a.detour, int(rng.integers(1 << 30)),
                out / a.part / f'{lv}~{run_id}_{i}.npz')

    done, branches, frames, i, t0 = 0, 0, 0, 0, time.time()
    with mp.get_context('fork').Pool(a.workers, maxtasksperchild=2) as pool:
        pending = []
        while True:
            go = dt.datetime.now() < stop_at and not (out / 'STOP').exists() and not (a.max_jobs and i >= a.max_jobs)
            while go and len(pending) < a.workers + 2 and not (a.max_jobs and i >= a.max_jobs):
                i += 1
                pending.append(pool.apply_async(job_mutated if a.mutate else job, (make_job(i),)))
            if not pending:
                break
            ready = [x for x in pending if x.ready()]
            if not ready:
                time.sleep(2)
                continue
            for x in ready:
                pending.remove(x)
                try:
                    r = x.get()
                except (IndexError, ValueError, KeyError, RuntimeError) as e:  # one broken episode (e.g. a randomized
                    print(f'job failed, skipped: {type(e).__name__}: {e}', flush=True)  # sprite corrupts RAM): go on
                    continue
                done += 1
                branches += r['branches']
                frames += r['frames']
                h = max(1e-9, (time.time() - t0) / 3600)
                print(time.strftime('%a %H:%M ') + f"{done:4d} {r['level']:22s} {r['branches']:5d} branches, "
                      f"{r['frames']:5d} frames, {r['detours']} detours | {r['minutes']} min | total {branches} branches "
                      f"({branches / h:.0f}/h), {frames} frames", flush=True)
    print('STOPPED', flush=True)


if __name__ == '__main__':
    main()
