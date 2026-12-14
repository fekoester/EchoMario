#!/usr/bin/env python
"""World-model data along the AZ teacher's full episodes (2026-12-13), for an A/B test of what the imagination
learns from: the teacher's own search candidates vs random plans.

Each job replays one full episode of oracle3.py --full (runs/smw/az_all/full/<policy>/<level>_<noop>.npz: level, start,
the chosen button of every decision; the emulator is deterministic, checked against the saved Mario state) on a
TRAINING level of the fold (the held-out levels are never replayed). Every 2nd decision the game is branched into
8 plans of 30 decisions, recorded exactly like smw_wm_collect.py --objects (same Recorder, same file format), twice
from the identical states:

  random  : plan 0 = the teacher's continuation (its next 30 buttons), 7 sticky random plans (smw_wm_collect's scheme,
            10 buttons);
  teacher : plan 0 the same, 7 of the search's candidates at that decision (all of them were played in the real game
            by the search): up to 3 dying ones with the highest value (got furthest before dying: near misses), up to
            3 surviving ones with the highest value, the rest random other candidates (door plans are not stored and
            not used). These are the hard cases next to each other: similar plans, different outcome. 19 buttons.

Output: <out>/random/train/<level>~az<noop>.npz and <out>/teacher/train/...; the trainer takes them with
--extra <out>/<arm>/train (the held-out test set stays runs/smw/obj_misc/test). Recorded statuses of the teacher
candidates are compared with the search's own (c_status): a sanity check of the replay.

    PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python scripts/dev/wm/az_wm_collect.py --workers 15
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
import oracle3  # noqa: E402
import smw_wm_collect as wc  # noqa: E402
from smw_objects import extract  # noqa: E402
from smw_transformer import OBS  # noqa: E402

DOOR = oracle3.SRC['door']


def pick_teacher(rng, plans, status, val, own, n):
    """n plans out of the decision's stored candidates: near-miss deaths, best survivors, random others."""
    keep = [i for i in range(len(plans)) if not np.array_equal(plans[i], own)]
    dead = sorted((i for i in keep if status[i] == 1), key=lambda i: -val[i])
    alive = sorted((i for i in keep if status[i] != 1), key=lambda i: -val[i])
    sel = dead[:3] + alive[:3]
    rest = [i for i in keep if i not in sel]
    if rest and len(sel) < n:
        sel += rng.choice(rest, min(n - len(sel), len(rest)), replace=False).tolist()
    return sel[:n]


def job(arg):
    path, cfg, out, seed = arg
    oracle3.CFG.update(cfg)
    wc.OBJECTS = True
    rng = np.random.default_rng(seed)
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    t0 = time.perf_counter()
    env = oracle3.full_env({'level': meta['level'], 'noop': meta['noop'], 'max_steps': meta['max_steps'],
                            'stagnation': meta['stagnation']})
    n_cand = z['n_cand'].astype(np.int64)
    off = np.r_[0, np.cumsum(n_cand)]
    first = z['c_first'][off[:-1] + z['chosen'].astype(np.int64)].astype(np.uint8)
    nd = np.array([(z['c_src'][off[d]:off[d + 1]] != DOOR).sum() for d in range(len(n_cand))])
    poff = np.r_[0, np.cumsum(nd)]
    recs = {'random': wc.Recorder(), 'teacher': wc.Recorder()}
    for r in recs.values():
        r.env = env
    ctx = {k: [] for k in recs}
    n_dec = len(first)
    mism, agree, checked, cand_used = 0, 0, 0, []
    for d in range(n_dec):
        o = extract(env)
        mism += int(np.abs(o['mario'].astype(np.float32) - z['mario'][d].astype(np.float32)).max() > 0.05)
        obs = np.asarray(env._obs(env._wram())[:OBS], np.float32)
        for k, r in recs.items():
            ctx[k].append(r.frame(obs))
        if d % wc.BRANCH_EVERY == 0:
            own = np.asarray([first[min(d + j, n_dec - 1)] for j in range(wc.PLAN)], np.uint8)
            through = env.through_exits
            env.through_exits = False
            recs['random'].branch(env, ctx['random'], wc.branch_plans(rng, own), 0)
            src = z['c_src'][off[d]:off[d + 1]]
            m = src != DOOR
            plans = z['c_plan'][poff[d]:poff[d + 1]]
            st = z['c_status'][off[d]:off[d + 1]][m]
            val = z['c_val'][off[d]:off[d + 1]][m].astype(np.float32)
            sel = pick_teacher(rng, plans, st, val, own, wc.N_PLANS - 1)
            rt = recs['teacher']
            n0 = len(rt.status)
            rt.branch(env, ctx['teacher'], [own] + [plans[i].astype(np.uint8) for i in sel], 2)
            for j, i in enumerate(sel):  # replay check: dead in the recording <=> dead in the search
                rec_dead = bool((rt.status[n0 + 1 + j] == 1).any())
                agree += int(rec_dead == (st[i] == 1))
                checked += 1
            cand_used.append(len(sel))
            env.through_exits = through
        done = False
        for _ in range(wc.DECIDE):
            _obs, _r, te, tr, _info = env.step(int(first[d]))
            if te or tr:
                done = True
                break
        if done:
            break
    env.close()
    name = f"{meta['level']}~az{meta['noop']}.npz"
    res = {'level': meta['level'], 'noop': meta['noop'], 'decisions': n_dec, 'mario_mismatch': mism,
           'teacher_status_agree': round(agree / max(1, checked), 4), 'minutes': round((time.perf_counter() - t0) / 60, 1)}
    for k, r in recs.items():
        p = Path(out, k, 'train', name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp.npz')
        res[k] = r.save(tmp, level=meta['level'], source=Path(path).name, detours=0)
        tmp.rename(p)
        res[k + '_trans'] = int(sum(int((np.asarray(s) == 0).sum()) + int((np.asarray(s) != 0).any())
                                    for s in r.status))
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', default='runs/smw/az_all/full/v3')
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--out', default='runs/smw/az_wm')
    p.add_argument('--workers', type=int, default=15)
    p.add_argument('--only', default='', help='comma-separated episode names (tests)')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    base = Path(a.base)
    cfg = json.loads((base / 'results.json').read_text())['config']
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    eps = []
    for f in sorted(Path(a.episodes).glob('*.npz')):
        if f.name.endswith('.tmp.npz') or (a.only and f.stem not in a.only.split(',')):
            continue
        level = json.loads(str(np.load(f)['meta']))['level']
        if fold_of[level] == a.fold:  # held-out level of the fold: never in the training data
            continue
        if all(Path(a.out, k, 'train', f"{level}~az{f.stem.rsplit('_', 1)[1]}.npz").exists()
               for k in ('random', 'teacher')):
            continue
        eps.append(f)
    print(f'{len(eps)} episodes on the training levels of fold {a.fold} to replay -> {a.out}', flush=True)
    jobs = [(str(f), cfg, a.out, a.seed * 100003 + i) for i, f in enumerate(eps)]
    t0, tot = time.time(), {'random': 0, 'teacher': 0, 'random_trans': 0, 'teacher_trans': 0}
    with mp.get_context('fork').Pool(a.workers, maxtasksperchild=1) as pool:
        for n, r in enumerate(pool.imap_unordered(job, jobs), 1):
            for k in tot:
                tot[k] += r[k]
            el = time.time() - t0
            print(time.strftime('%H:%M:%S ') + f"{n:3d}/{len(jobs)} {r['level']:18s} {r['noop']:3d} | {r['decisions']:4d} "
                  f"dec, mario mismatch {r['mario_mismatch']}, teacher deaths agree {r['teacher_status_agree']:.3f} | "
                  f"{r['minutes']} min | plans random {tot['random']} teacher {tot['teacher']}, transitions "
                  f"{tot['random_trans']} / {tot['teacher_trans']} | ~{el / n * (len(jobs) - n) / 3600:.1f} h left",
                  flush=True)
    print('AZ WM COLLECT DONE', flush=True)


if __name__ == '__main__':
    main()
