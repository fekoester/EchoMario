#!/usr/bin/env python
"""Checks behind the think videos (2026-12-12; Felix's observations: imagined enemy boxes one box to the left, not all
objects boxed, Mario stuck in water, doors never taken). Replays a think_record.py / think_oracle.py episode and per
decision compares with the real game:
  - sprites: the model's imagined sprites after 1 and 4 decisions (chosen plan) vs the real sprites then (same slot),
    in level pixels; two readings of the imagined coordinates: A = relative to imagined Mario, B = relative to Mario
    at the decision (what the model's sprite x/y really is shows in which reading matches);
  - which objects exist that the model has no box for (extended / cluster objects, sprites the model drops);
  - water: Mario's swim flag, his y, the buttons chosen while swimming;
  - doors / pipes: from every decision, 'up' (and 'down') held for 2 decisions in a copy of the game: does it lead
    out of the room (an exit the planner could have taken)?

    PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python scripts/dev/wm/think_check.py runs/smw/videos/think/L54_0_model.pkl
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_objects import extract  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

BTN = ['idle', 'R', 'Rrun', 'jump', 'Rjump', 'RrunJ', 'L', 'Ljump', 'up', 'down']


def mario_w(env) -> np.ndarray:
    w = env._wram()
    return np.array([int(w[0x94]) | int(w[0x95]) << 8, int(w[0x96]) | int(w[0x97]) << 8], float)


def try_exit(env, button: int, n: int = 8) -> bool:
    st = env.get_sim_state()
    env.through_exits = False
    ok = False
    for _ in range(n):
        _o, _r, te, _tr, info = env.step(button)
        if info['exit']:
            ok = True
            break
        if te:
            break
    env.set_sim_state(st)
    env.through_exits = True
    return ok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('rec')
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    a = p.parse_args()
    rec = pickle.load(open(a.rec, 'rb'))
    cfg = json.loads((Path(a.base) / 'results.json').read_text())['config']
    env = SMWEnv(rec['level'], max_steps=rec['max_steps'], **grid_kwargs(cfg))
    env.through_exits = True
    _o, info = env.reset()
    env.set_render(False)
    for _ in range(rec['noop']):
        env.step(0)
    model = rec['agent'] == 'model'
    real = []  # per decision: Mario world xy, objects
    doors, swim, rooms = [], [], []
    for d, dec in enumerate(rec['decisions']):
        o = extract(env)
        w = env._wram()
        real.append((mario_w(env), o, int(info.get('room', 0)) if isinstance(info, dict) else 0))
        swim.append(bool(w[0x75]))
        if d % 2 == 0:
            up, down = try_exit(env, 8), try_exit(env, 9)
            if up or down:
                doors.append((d, 'up' if up else 'down', dec['button'], float(info.get('progress', 0))))
        done = False
        for _ in range(4):
            _o, _r, te, tr, info = env.step(dec['button'])
            if te or tr:
                done = True
                break
        rooms.append(int(info['room']))
        if done:
            break
    real.append((mario_w(env), extract(env), int(info['room'])))
    env.close()
    print(f"{rec['level']} {rec['agent']}: {len(rec['decisions'])} decisions, progress {info['progress']:.2f}, "
          f"rooms passed {info['room']}")

    if model:  # imagined vs real sprites
        for k in (0, 3):
            err = {'A': [], 'B': []}
            n_real = n_imag = n_both = 0
            for d, dec in enumerate(rec['decisions']):
                if d + k + 1 >= len(real) or real[d][2] != real[d + k + 1][2]:
                    continue
                m0, _o0, _ = real[d]
                m1, o1, _ = real[d + k + 1]
                rs = np.asarray(o1['sprites'], float)
                im = np.asarray(dec['spr'][k], float)  # present, type, x, y (slot order)
                for i in range(len(rs)):
                    rp, ip = rs[i, 0] > 0, im[i, 0] > 0
                    n_real += rp
                    n_imag += ip
                    if rp and ip and int(rs[i, 1]) == int(im[i, 1]):
                        n_both += 1
                        w_real = m1 + rs[i, 3:5]
                        err['A'].append(m0 + dec['move'][0][k] + im[i, 2:4] - w_real)
                        err['B'].append(m0 + im[i, 2:4] - w_real)
            for key, e in err.items():
                e = np.asarray(e)
                if len(e):
                    print(f'  sprites {k + 1} decision(s) ahead, reading {key}: mean error x {e[:, 0].mean():+6.1f} y '
                          f'{e[:, 1].mean():+6.1f} px, median |x| {np.median(np.abs(e[:, 0])):5.1f}, |y| '
                          f'{np.median(np.abs(e[:, 1])):5.1f} (n {len(e)})')
            print(f'  slots with a real sprite {n_real}, imagined {n_imag}, both with the same type {n_both}')
    ext = Counter()
    clu = Counter()
    spr_types = Counter()
    for _m, o, _r in real:
        ext.update(int(t) for t in np.asarray(o['extended'])[:, 0] if t)
        clu.update(int(t) for t in np.asarray(o['cluster'])[:, 0] if t)
        spr_types.update(int(s[1]) for s in np.asarray(o['sprites']) if s[0])
    print(f'  objects seen (decision frames): sprites {dict(spr_types.most_common(8))}, extended '
          f'{dict(ext.most_common(6))}, cluster {dict(clu.most_common(6))}')
    sw = np.asarray(swim)
    if sw.any():
        idx = np.nonzero(sw)[0]
        btn = Counter(BTN[rec['decisions'][i]['button']] for i in idx)
        ys = [real[i][0][1] for i in idx]
        print(f'  swimming in {sw.sum()} of {len(sw)} decisions (first {idx[0]}, last {idx[-1]}); y {min(ys):.0f}..'
              f'{max(ys):.0f}; buttons while swimming {dict(btn.most_common())}')
        # consecutive same button: in SMW a swim stroke needs a NEW press of jump
        held = sum(1 for i in idx[1:] if rec['decisions'][i]['button'] == rec['decisions'][i - 1]['button']
                   and BTN[rec['decisions'][i]['button']].lower().endswith(('jump', 'j')))
        print(f'  swimming decisions where a jump button is simply held from the previous decision: {held}')
    print(f'  exits available (up/down held 2 decisions leaves the room) at {len(doors)} checked decisions'
          + (f': first at decision {doors[0][0]} ({doors[0][1]}, progress {doors[0][3]:.2f}), last at '
             f'{doors[-1][0]}; chosen button there: {dict(Counter(BTN[x[2]] for x in doors))}' if doors else ''))


if __name__ == '__main__':
    main()
