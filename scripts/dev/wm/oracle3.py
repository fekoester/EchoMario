#!/usr/bin/env python
"""AlphaZero-style teacher (2026-12-12): oracle2's search (real game as the model) with a learned proposal network
(az_net.py), trained on the search's own results (expert iteration).

Per decision the candidates are oracle2's (shifted best, mutations, every one of the 19 buttons held, door plans when
stalled) plus --policy-plans closed-loop proposals: the network picks each button of the plan from the real scene of
the rollout (one greedy, the rest sampled with temperature 1 and --eps random buttons). Without a network (version 0)
those slots are sticky random plans, so version 0 is oracle2's search. Value as oracle2 (exit bonus once per door).
The network's training target is the search result: for each first button the best real value among the candidates
starting with it (az_train.py turns them into a soft target).

Self-play is cut into segments of --decisions decisions that start at a random point of an A* teacher run on a
training level of the fold (the prefix is replayed, so the whole level is covered from the start); a fixed set of
segments on the held-out levels is played once by every network version (eval, paired across versions).

Speed (the emulator is ~95 % of the time: 0.79 ms per 2-frame step, the network 0.6 ms per call):
  - no extra think rollouts; identical candidates are played once;
  - prefix reuse: the emulator states along the chosen plan are kept, so at the next decision the shifted plan
    replays only its last decision and each mutation starts where it first differs (checked against the real RAM);
  - a scheduler keeps every worker busy all the time; the trainer runs on the GPU in parallel (az_train.py) and
    workers switch to a new network version at their next segment.
Data per decision (~1-2 KB compressed): the scene's objects, every candidate's first button / source / status / value
and the buttons of every non-door candidate, so any rollout can be replayed later (segment start + chosen buttons).

    PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python scripts/dev/wm/oracle3.py --workers 15 --hours 9
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from oracle2 import (DECIDE, MOVE, N_FULL, PLAN, door_key, door_plans, door_used, mario_xy, rand_buttons,  # noqa: E402
                     sticky, value)
from smw_objects import extract  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

warnings.filterwarnings('ignore')
CFG: dict = {}
NET = {'path': None, 'net': None}
SRC = {'shifted': 0, 'mutation': 1, 'held': 2, 'sticky': 3, 'policy': 4, 'door': 5}
OBS_KEYS = ('mario', 'sprites', 'extended', 'cluster', 'tiles', 'flags', 'misc')


def get_net(path):
    if path != NET['path']:
        NET['net'] = None
        if path:
            import torch  # noqa: PLC0415
            torch.set_num_threads(1)
            from az_net import load  # noqa: PLC0415
            NET['net'] = load(path)
        NET['path'] = path
    return NET['net']


def ram_hash(env) -> int:
    return zlib.crc32(env._wram().tobytes())


def play(env, plan, root, max0, k0=0, start=None, save=False, xy0=None, choose=None):
    """Plays decisions k0.. of a plan in the real game from `start` (the state after k0 decisions; None = the root)
    and restores the root. choose(k) -> button picks each button from the scene (closed-loop proposals; plan is then
    filled in). Returns (status, gain, far, door key), and with save the (state, RAM hash) after each decision."""
    if start is not None:
        env.set_sim_state(start)
    status, far, key, states = 0, 0.0, None, []
    env.through_exits = False
    for k in range(k0, PLAN):
        if choose is not None:
            plan[k] = choose(k)
        b = int(plan[k])
        for _ in range(DECIDE):
            env.emulate(b)
            _o, _r, _te, _tr, info = env._after_step(compute_obs=False)
            if xy0 is not None:
                far = max(far, float(np.abs(mario_xy(env) - xy0).sum()) / 16)
            if info['died']:
                status = 1
            elif info['exit']:
                status, key = 3, door_key(env)
            elif info['reached_goal'] or info['left_level']:
                status = 2
            if status:
                break
        if status:
            if choose is not None:
                plan[k + 1:] = plan[k]
            break
        if save:
            states.append((env.get_sim_state(), ram_hash(env)))
    gain = (env.track.max_x - max0) / 16
    env.set_sim_state(root)
    env.through_exits = True
    return (status, gain, far, key), states


def segment_env(job: dict) -> SMWEnv | None:
    z = np.load(job['run'])
    env = SMWEnv(str(z['level']), max_steps=10 ** 7, stagnation_steps=10 ** 7, **grid_kwargs(CFG))
    env.through_exits = bool(z['through_exits'])
    env.reset()
    env.set_render(False)
    for _ in range(int(z['noop'])):
        env.step(0)
    for a in z['actions'][:job['t']]:
        _o, _r, te, tr, _info = env.step(int(a))
        if te or tr:
            env.close()
            return None
    env.through_exits = True
    env.track.steps = env.track.since_progress = 0
    return env


def full_env(job: dict) -> SMWEnv:
    """A whole-level episode exactly like oracle2.start_env: from the level start after `noop` idle steps, through
    exits, ended by death, goal, --max-steps or --stagnation steps without new x."""
    env = SMWEnv(job['level'], max_steps=job['max_steps'], **grid_kwargs(CFG))
    env.through_exits = True
    env.reset()
    env.set_render(False)
    for _ in range(job['noop']):
        env.step(0)
    env.stagnation_steps = job['stagnation']
    return env


def segment(job: dict) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(job['seed'])
    env = full_env(job) if job.get('full') else segment_env(job)
    if env is None:
        return {'job': job, 'error': 'prefix ended'}
    net = get_net(job['policy'])
    if net is not None:
        from az_net import logits_one  # noqa: PLC0415
    base_p = np.r_[np.ones(MOVE), np.full(N_FULL - MOVE, job['rare'])]
    base_p /= base_p.sum()
    prev_plan, prev_btn, cache, used = np.zeros(PLAN, np.uint8), 0, None, []
    rec = {k: [] for k in OBS_KEYS + ('prev', 'stalled', 'since', 'chosen', 'n_cand', 'c_first', 'c_src', 'c_status',
                                      'c_val', 'c_plan')}
    gain_total, died, goal, rooms, n_policy_win, n_reused, n_played, steps = 0.0, False, False, 0, 0, 0, 0, 0
    info = {'room': getattr(env, 'room', 0)}
    for _d in range(job['decisions']):
        since = env.track.since_progress
        stalled = since >= job['stall_exit']
        root, xy0, max0 = env.get_sim_state(), mario_xy(env), env.track.max_x
        o = extract(env)
        shifted = np.r_[prev_plan[1:], prev_plan[-1:]].astype(np.uint8)
        cand, src, seen = [], [], set()

        def add(p, s):
            kb = p.tobytes()
            if kb not in seen:
                seen.add(kb)
                cand.append(p)
                src.append(s)

        add(shifted, SRC['shifted'])
        for _ in range(job['n_mut']):
            add(np.where(rng.random(PLAN) < 0.2, rand_buttons(rng, PLAN, job['rare']), shifted).astype(np.uint8),
                SRC['mutation'])
        for a in range(N_FULL):
            add(np.full(PLAN, a, np.uint8), SRC['held'])
        for _ in range(job['sticky'] + (0 if net is not None else job['policy_plans'])):
            add(sticky(rng, job['rare']), SRC['sticky'])
        if job['door_plans']:
            for p in door_plans(env, stalled):
                add(p, SRC['door'])
        use_cache = cache is not None and not stalled and not job.get('no_cache')
        res, best_v, best_states, best_i = [], -np.inf, None, -1

        def consider(i, r, states, prefix):
            nonlocal best_v, best_states, best_i
            if stalled:
                return
            v = float(value([r], False, job, rng, used)[0])
            if v > best_v:
                best_v, best_i, best_states = v, i, prefix + states

        for i, p in enumerate(cand):
            k0, start, prefix = 0, None, []
            if use_cache and src[i] in (SRC['shifted'], SRC['mutation']):
                diff = np.nonzero(p != shifted)[0]
                f = min(int(diff[0]) if len(diff) else PLAN - 1, PLAN - 1, len(cache) - 1)
                if f >= 1:
                    k0, start, prefix = f, cache[f][0], cache[1:f + 1]
                    n_reused += f
            r, states = play(env, p, root, max0, k0, start, save=not stalled, xy0=xy0 if stalled else None)
            n_played += PLAN - k0
            res.append(r)
            consider(i, r, states, prefix)
        if net is not None:  # closed-loop proposals
            for j in range(job['policy_plans']):
                temp = 0.0 if j == 0 else 1.0
                p = np.zeros(PLAN, np.uint8)
                last = [prev_btn]

                def choose(k, temp=temp, last=last):
                    lg = logits_one(net, extract(env), last[0], env.track.since_progress >= job['stall_exit'],
                                    env.track.since_progress)
                    if temp == 0.0:
                        a = int(np.argmax(lg))
                    else:
                        q = np.exp((lg - lg.max()) / temp)
                        q = (1 - job['eps']) * q / q.sum() + job['eps'] * base_p
                        a = int(rng.choice(N_FULL, p=q / q.sum()))
                    last[0] = a
                    return a

                r, states = play(env, p, root, max0, 0, None, save=not stalled, xy0=xy0 if stalled else None,
                                 choose=choose)
                n_played += PLAN
                if p.tobytes() in seen:
                    continue
                seen.add(p.tobytes())
                cand.append(p)
                src.append(SRC['policy'])
                res.append(r)
                consider(len(cand) - 1, r, states, [])
        val = value(res, stalled, job, rng, used)
        b = int(np.argmax(val))
        cache = [(root, 0)] + best_states if (not stalled and b == best_i and best_states is not None) else None
        n_policy_win += int(src[b] == SRC['policy'])
        for k in OBS_KEYS:
            rec[k].append(np.asarray(o[k]))
        rec['prev'].append(prev_btn)
        rec['stalled'].append(stalled)
        rec['since'].append(min(since, 32767))
        rec['chosen'].append(b)
        rec['n_cand'].append(len(cand))
        rec['c_first'].append(np.array([p[0] for p in cand], np.uint8))
        rec['c_src'].append(np.array(src, np.uint8))
        rec['c_status'].append(np.array([r[0] for r in res], np.uint8))
        rec['c_val'].append(val.astype(np.float16))
        rec['c_plan'].append(np.stack([p for p, s in zip(cand, src) if s != SRC['door']]))
        prev_plan, prev_btn = cand[b], int(cand[b][0])
        done = False
        for _ in range(DECIDE):
            room = info.get('room')
            key, mx = door_key(env), env.track.max_x
            _obs, _rew, te, tr, info = env.step(prev_btn)
            steps += 1
            if info.get('room') == room:  # new ground (px / 16); a new room starts its own furthest x
                gain_total += max(0, env.track.max_x - mx) / 16
            if room is not None and info.get('room') != room:
                used.append(key)
                rooms += 1
            if te or tr:
                done = True
                break
        if cache is not None and (done or len(cache) < 2 or cache[1][1] != ram_hash(env)):
            cache = None  # the real step did not land on the cached state
        elif cache is not None:
            cache = cache[1:]  # cache[j]: the state after j decisions of the shifted plan from the new root
        if done:
            died, goal = bool(info.get('died')), bool(info.get('reached_goal'))
            break
    env.close()
    n = len(rec['chosen'])
    meta = {**{k: v for k, v in job.items() if k not in ('run',)}, 'run': Path(job['run']).name if 'run' in job else None,
            'level': job['level'] if job.get('full') else str(np.load(job['run'])['level']), 'decisions_played': n,
            'gain': round(gain_total, 2),
            'died': died, 'goal': goal, 'rooms': rooms, 'policy_wins': n_policy_win,
            'reused_frac': round(n_reused / max(1, n_played + n_reused), 3),
            'seconds': round(time.perf_counter() - t0, 1)}
    if job.get('full'):  # oracle2's episode summary (progress: room 0's x, 1.0 only with the goal)
        meta.update({'progress': float(info['progress']), 'goal': bool(info['reached_goal']),
                     'died': bool(info['died']), 'rooms': int(info['room']), 'doors_taken': len(used), 'steps': steps,
                     'stagnated': bool(info.get('stagnated'))})
    if n:
        out = Path(job['out'])
        out.parent.mkdir(parents=True, exist_ok=True)
        arr = {k: np.stack(rec[k]) for k in OBS_KEYS}
        arr['mario'] = arr['mario'].astype(np.float16)
        np.savez_compressed(out.with_suffix('.tmp.npz'), **arr, prev=np.array(rec['prev'], np.uint8),
                            stalled=np.array(rec['stalled'], bool), since=np.array(rec['since'], np.int16),
                            chosen=np.array(rec['chosen'], np.int16), n_cand=np.array(rec['n_cand'], np.int16),
                            c_first=np.concatenate(rec['c_first']), c_src=np.concatenate(rec['c_src']),
                            c_status=np.concatenate(rec['c_status']), c_val=np.concatenate(rec['c_val']),
                            c_plan=np.concatenate(rec['c_plan']), meta=json.dumps(meta))
        out.with_suffix('.tmp.npz').rename(out)
    return meta


def init(cfg: dict) -> None:
    CFG.update(cfg)


RUNS: dict = {}


def segment_specs(fold: int, part: str, n: int, seed: int, base: Path) -> list[dict]:
    """n segment starts (A* run file, step t) on the part's levels: a random run, t uniform over its steps (but
    at least 40 steps before its end)."""
    if (fold, part) not in RUNS:
        RUNS[(fold, part)] = _runs(fold, part, base)
    runs = RUNS[(fold, part)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        f, length = runs[rng.integers(len(runs))]
        out.append({'run': f, 't': int(rng.integers(0, max(1, length - 40)))})
    return out


def _runs(fold: int, part: str, base: Path) -> list:
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    runs = []
    for f in sorted(glob.glob(str(base / 'data' / 'iter0_*.npz'))):
        z = np.load(f)
        if part == 'all' or (fold_of[str(z['level'])] == fold) == (part == 'test'):
            runs.append((f, len(z['actions'])))
    return runs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--root', default='runs/smw/az')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--workers', type=int, default=15)
    p.add_argument('--hours', type=float, default=9.0)
    p.add_argument('--decisions', type=int, default=80, help='decisions per self-play segment')
    p.add_argument('--train-part', default='train', help="self-play levels: train (the fold's training levels) or "
                   "all (2026-12-13: the teacher may learn every level; only the student must not)")
    p.add_argument('--eval-part', default='test', help='eval segments on: test (held-out levels) or all')
    p.add_argument('--eval-every', type=float, default=0.0, help='minutes between version evals (newest version; '
                   '0 = every version)')
    p.add_argument('--eval-segments', type=int, default=32)
    p.add_argument('--eval-decisions', type=int, default=60)
    p.add_argument('--mutations', type=int, default=6)
    p.add_argument('--sticky', type=int, default=2, help='sticky random plans next to the network proposals')
    p.add_argument('--policy-plans', type=int, default=12)
    p.add_argument('--eps', type=float, default=0.05)
    p.add_argument('--rare', type=float, default=0.15)
    p.add_argument('--one', default='', help='debug: play one segment RUN:T with POLICY (or none) and print it')
    p.add_argument('--policy', default='')
    p.add_argument('--no-cache', action='store_true', help='debug: no prefix reuse (must give the same decisions)')
    p.add_argument('--full', default='', help='full-level evaluation instead of self-play: whole episodes like '
                   'oracle2 (every level, --starts) with --policy, results -> this json (resumed), the decisions '
                   '-> <root>/full/<policy>/')
    p.add_argument('--starts', default='0,20')
    p.add_argument('--levels', default='', help='--full: only these levels (comma-separated)')
    p.add_argument('--first-from', default='', help='--full: play the (level, start) pairs of this result json first '
                   '(e.g. oracle2_all.json: paired comparison early), then start 0 (A*), then the rest')
    p.add_argument('--max-steps', type=int, default=7200)
    p.add_argument('--stagnation', type=int, default=900)
    a = p.parse_args()
    base, root = Path(a.base), Path(a.root)
    cfg = json.loads((base / 'results.json').read_text())['config']
    common = {'n_mut': a.mutations, 'sticky': a.sticky, 'policy_plans': a.policy_plans, 'eps': a.eps, 'rare': a.rare,
              'door_plans': True, 'exit_value': 5.0, 'stall_exit': 120, 'stall_exit_value': 30.0,
              'stall_explore': 0.5, 'stall_noise': 2.0}
    if a.one:
        init(cfg)
        run, t = a.one.rsplit(':', 1)
        m = segment({'run': run, 't': int(t), 'seed': 0, 'decisions': a.decisions, 'policy': a.policy or None,
                     'no_cache': a.no_cache, 'out': str(root / 'debug' / f'one{"_nocache" if a.no_cache else ""}.npz'),
                     **common})
        print(json.dumps(m))
        return
    if a.full:
        full_eval(a, base, root, cfg, common)
        return
    root.mkdir(parents=True, exist_ok=True)
    (root / 'policy').mkdir(exist_ok=True)
    eval_specs = segment_specs(a.fold, a.eval_part, a.eval_segments, 12345, base)
    if a.eval_part == 'all':  # one segment per level: a random run of the level, t uniform
        by_level = {}
        for f, n in _runs(a.fold, 'all', base):
            by_level.setdefault(str(np.load(f)['level']), []).append((f, n))
        rng_e = np.random.default_rng(12345)
        eval_specs = []
        for lv in sorted(by_level):
            f, n = by_level[lv][rng_e.integers(len(by_level[lv]))]
            eval_specs.append({'run': f, 't': int(rng_e.integers(0, max(1, n - 40)))})
    end = time.time() + 3600 * a.hours
    log = open(root / 'selfplay.log', 'a')

    def say(s):
        line = time.strftime('%a %H:%M:%S ') + s
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()

    def versions():
        return sorted(int(f.stem[1:]) for f in (root / 'policy').glob('v*.pt'))

    def policy_path(v):
        return str(root / 'policy' / f'v{v}.pt') if v > 0 else None

    n_train = len(list((root / 'train').glob('*.npz'))) if (root / 'train').exists() else 0
    evaluated = {int(d.name[1:]) for d in (root / 'eval').glob('v*')} if (root / 'eval').exists() else set()
    say(f'self-play start: {a.workers} workers, segments of {a.decisions} decisions, {n_train} training segments so '
        f'far, network versions {versions() or "none (v0 = oracle2 search)"}; eval: {len(eval_specs)} {"held-out" if a.eval_part == "test" else "all-level"} '
        f'segments of {a.eval_decisions} decisions per version')
    pending_eval: list[dict] = []
    seg_id = n_train
    stats = {'dec': 0, 't0': time.time()}

    last_eval = [0.0]

    def next_job():
        nonlocal seg_id
        vs = [0] + versions()
        todo = [v for v in vs if v not in evaluated]
        if a.eval_every > 0:  # only the newest version, at most every --eval-every minutes (v0 always)
            todo = [v for v in todo if v == 0] + ([vs[-1]] if vs[-1] not in evaluated and vs[-1] != 0
                                                  and time.time() - last_eval[0] > 60 * a.eval_every else [])
        for v in todo:
            if v not in evaluated:
                evaluated.add(v)
                last_eval[0] = time.time()
                for i, s in enumerate(eval_specs):
                    pending_eval.append({**s, 'seed': 100000 + i, 'decisions': a.eval_decisions,
                                         'policy': policy_path(v), 'version': v, 'kind': 'eval', 'id': i,
                                         'out': str(root / 'eval' / f'v{v}' / f'{i:03d}.npz'), **common})
        if pending_eval:
            return pending_eval.pop(0)
        v = vs[-1]
        s = segment_specs(a.fold, a.train_part, 1, 7 * seg_id + 1, base)[0]
        seg_id += 1
        return {**s, 'seed': seg_id, 'decisions': a.decisions, 'policy': policy_path(v), 'version': v,
                'kind': 'train', 'id': seg_id, 'out': str(root / 'train' / f'{seg_id:06d}_v{v}.npz'), **common}

    with mp.get_context('fork').Pool(a.workers, initializer=init, initargs=(cfg,), maxtasksperchild=10) as pool:
        inflight = []
        while True:
            stop = time.time() > end or (root / 'STOP').exists()
            while not stop and len(inflight) < a.workers:
                inflight.append(pool.apply_async(segment, (next_job(),)))
            for r in [r for r in inflight if r.ready()]:
                inflight.remove(r)
                try:
                    m = r.get()
                except Exception as e:  # noqa: BLE001
                    say(f'segment failed: {e!r}')
                    continue
                if 'error' in m:
                    continue
                stats['dec'] += m['decisions_played']
                rate = stats['dec'] / max(1.0, time.time() - stats['t0'])
                say(f"{m['kind']:5s} v{m['version']} {m['level']:18s} t {m['t']:5d} | {m['decisions_played']:3d} dec "
                    f"gain {m['gain']:6.1f} died {int(m['died'])} goal {int(m['goal'])} rooms {m['rooms']} | "
                    f"policy wins {m['policy_wins']:3d} reused {m['reused_frac']:.2f} | {m['seconds']:4.0f} s | "
                    f"{rate:.2f} dec/s")
            if stop and not inflight:
                break
            time.sleep(1)
    say('SELF-PLAY DONE')


def full_eval(a, base: Path, root: Path, cfg: dict, common: dict) -> None:
    """Whole levels like oracle2.py (same start, exits, max steps, stagnation, progress) with the search + network,
    so the teacher compares per level with A* (astar_rescored.json, start 0), the old oracle (oracle_p24*.json) and
    oracle2 (oracle2_all.json); az_full_compare.py makes the table."""
    tag = Path(a.policy).stem if a.policy else 'v0'
    m = np.load(base / 'student' / 'meta.npz')
    levels = sorted({str(x) for x in m['levels']})
    if a.levels:
        levels = [lv for lv in levels if lv in set(a.levels.split(','))]
    pairs = [(lv, int(n)) for lv in levels for n in a.starts.split(',')]
    first = set()
    if a.first_from:
        first = {(r['level'], int(r['noop'])) for r in json.loads(Path(a.first_from).read_text())}
    pairs.sort(key=lambda q: (q not in first, q[1] != 0, q))
    out = Path(a.full)
    rows = json.loads(out.read_text()) if out.exists() else []
    have = {(r['level'], r['noop']) for r in rows}
    jobs = [{'full': True, 'level': lv, 'noop': n, 'seed': 500000 + i, 'decisions': 10 ** 7,
             'max_steps': a.max_steps, 'stagnation': a.stagnation, 'policy': a.policy or None, 'version': tag,
             'kind': 'full', 'id': i, 'no_cache': a.no_cache, 'out': str(root / 'full' / tag / f'{lv}_{n}.npz'),
             **common} for i, (lv, n) in enumerate(pairs) if (lv, n) not in have]
    nw = max(1, min(a.workers, len(jobs)))
    print(time.strftime('%H:%M:%S ') + f'full-level eval of {tag}: {len(rows)} episodes done before, {len(jobs)} to '
          f'play on {nw} workers ({len(first)} paired with {a.first_from or "-"} first, then start 0)', flush=True)
    t0, secs = time.time(), []
    with mp.get_context('fork').Pool(nw, initializer=init, initargs=(cfg,), maxtasksperchild=2) as pool:
        for r in pool.imap_unordered(segment, jobs):
            r.pop('out', None)
            rows.append(r)
            secs.append(r['seconds'])
            out.write_text(json.dumps(rows, indent=1))
            left = len(jobs) - len(secs)
            eta = left * np.mean(secs) / nw / 3600
            print(time.strftime('%H:%M:%S ') + f"{len(secs):3d}/{len(jobs)} {r['level']:18s} {r['noop']:3d} prog "
                  f"{r['progress']:.2f} goal {int(r['goal'])} died {int(r['died'])} rooms {r['rooms']}"
                  f"{' stagnated' if r['stagnated'] else ''} | {r['decisions_played']} dec, policy wins "
                  f"{r['policy_wins'] / max(1, r['decisions_played']):.2f} | {r['seconds']:.0f} s | mean prog "
                  f"{np.mean([x['progress'] for x in rows]):.3f} | ~{eta:.1f} h left", flush=True)
    print(time.strftime('%H:%M:%S ') + f"{tag} full levels: prog {np.mean([x['progress'] for x in rows]):.3f} goal "
          f"{np.mean([x['goal'] for x in rows]):.3f} died {np.mean([x['died'] for x in rows]):.3f} (n {len(rows)}) -> "
          f"{out}  FULL EVAL DONE", flush=True)


if __name__ == '__main__':
    main()
