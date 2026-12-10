#!/usr/bin/env python
"""Killer spots, stage B: the real game, the comparison and pictures (2026-12-10). Reads spot_model.py's output, plays
the planner's pick and the best real survivor of every (spot, offset) in the real game from the saved state (objects
after every decision), and compares with what the model imagined for the same plans:
  - the decision where imagined and real Mario first differ by > 16 px, and by > 48 px
  - the real end of the pick (death decision) and what the model imagined up to it (P(dead) summed, Mario error)
  - the real death cause: a sprite within 32 px of Mario at the death (enemy: its type) or none (pit / other)
One PNG per spot (offset with survivors, else the first): the terrain around Mario at the start (Map16 tiles of the
saved wide map: white = air, dark = everything else, black = outside the level), real paths (solid) and imagined paths
(dashed) of Mario for the pick (red) and the survivor (green), and the real (o) / imagined (x) positions of the sprites
near the pick's path. ROM-derived pictures: keep them out of git (runs/).

    PYTHONPATH=scripts:src:scripts/dev/wm .venv/bin/python scripts/dev/wm/spot_real.py runs/smw/obj_f0/deaths_fr \
        --spots spots_ospFR.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from death_real import CFG, play  # noqa: E402
from smw_obj_model import WIDE_C0, WIDE_R0  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

AIR = 0x25


def replay(level: str, max_steps: int, sim, plans: dict, cfg) -> dict:
    env = SMWEnv(level, max_steps=max_steps, **grid_kwargs(cfg))
    env.reset()
    env.set_render(False)
    env.through_exits = False
    env.set_sim_state(sim)
    from death_real import mario_xy  # noqa: PLC0415
    xy0 = mario_xy(env)
    out = {}
    for k, plan in plans.items():
        st, k_end, gain, traj = play(env, plan, objects=True)
        out[k] = {'status': st, 'k_end': k_end, 'gain': gain, 'traj': traj}
    env.close()
    return {'xy0': xy0, **out}


def paths(start_mario: np.ndarray, xy0, real: dict, imag: list[dict]):
    """Map pixel coordinates (x of Mario's centre, y of his feet) of the real and imagined Mario per decision."""
    x0 = WIDE_C0 * 16 + start_mario[2] * 16
    y0 = WIDE_R0 * 16 + start_mario[3] * 16
    rp = np.array([[x0, y0]] + [[x0 + t['xy'][0] - xy0[0], y0 + t['xy'][1] - xy0[1]] for t in real['traj']], float)
    ip = np.array([[x0, y0]] + [[x0 + s['move'][0], y0 + s['move'][1]] for s in imag], float)
    return rp, ip


def sprite_pts(mario_path: np.ndarray, frames: list[np.ndarray]) -> list[np.ndarray]:
    """Sprites (12, 20) relative to Mario per decision -> map pixel centres of the present ones."""
    out = []
    for (mx, mf), sp in zip(mario_path[1:], frames):
        sp = np.asarray(sp, float)
        pr = sp[:, 0] > 0
        out.append(np.stack([mx + sp[pr, 3], mf - 16 + sp[pr, 4], sp[pr, 1]], -1) if pr.any() else np.zeros((0, 3)))
    return out


def draw(path: Path, title: str, tiles: np.ndarray, start_sprites: np.ndarray, start_mario, res: dict) -> None:
    img = np.where(tiles == AIR, 1.0, np.where(tiles >= 0x200, 0.0, 0.45))
    fig, ax = plt.subplots(figsize=(15, 7))
    ax.imshow(img, cmap='gray', vmin=0, vmax=1, extent=(0, tiles.shape[1] * 16, tiles.shape[0] * 16, 0),
              interpolation='nearest')
    xs, ys = [], []
    for name, col in (('pick', 'red'), ('surv', 'green')):
        if name not in res:
            continue
        r = res[name]
        ax.plot(*r['rp'].T, '-', color=col, lw=2.2, label=f"{name} real ({'dies' if r['status'] == 1 else 'lives'}, "
                f"{r['gain']:.1f} tiles)")
        ax.plot(*r['ip'][:len(r['rp'])].T, '--', color=col, lw=1.6, label=f'{name} imagined (P(dead) {r["pd"]:.2f})')
        for k in range(0, len(r['rp']), 4):
            ax.annotate(str(k), r['rp'][k], color=col, fontsize=7)
        if r['status'] == 1:
            ax.plot(*r['rp'][-1], 'X', color=col, ms=14)
        xs += list(r['rp'][:, 0]) + list(r['ip'][:len(r['rp']), 0])
        ys += list(r['rp'][:, 1]) + list(r['ip'][:len(r['rp']), 1])
        if name == 'pick':  # sprites near the pick's path: real (o), imagined (x), every 2nd decision
            for k in range(0, len(r['spr_real']), 2):
                a = min(1.0, 0.25 + k / max(len(r['spr_real']), 1))
                if len(r['spr_real'][k]):
                    ax.scatter(*r['spr_real'][k][:, :2].T, s=22, facecolors='none', edgecolors='blue', alpha=a)
                if k < len(r['spr_imag']) and len(r['spr_imag'][k]):
                    ax.scatter(*r['spr_imag'][k][:, :2].T, s=22, marker='x', color='orange', alpha=a)
    x0 = WIDE_C0 * 16 + start_mario[2] * 16
    f0 = WIDE_R0 * 16 + start_mario[3] * 16
    pr = start_sprites[:, 0] > 0
    for s in start_sprites[pr]:
        ax.annotate(f'{int(s[1]):02X}', (x0 + s[3], f0 - 16 + s[4]), color='purple', fontsize=8)
    if xs:
        ax.set_xlim(max(0, min(xs) - 120), min(tiles.shape[1] * 16, max(xs) + 160))
        ax.set_ylim(min(tiles.shape[0] * 16, max(ys) + 64), max(0, min(ys) - 96))
    ax.set_title(title, fontsize=10)
    ax.legend(loc='lower left', fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('deaths')
    p.add_argument('--spots', default='spots_ospFR.pkl')
    a = p.parse_args()
    d_dir = Path(a.deaths)
    cfg = json.loads(open(CFG).read())['config']
    spots = pickle.load(open(d_dir / a.spots, 'rb'))
    out_dir = d_dir / ('pics_' + Path(a.spots).stem)
    out_dir.mkdir(exist_ok=True)
    rows = []
    by_spot = defaultdict(dict)
    for (name, off), v in spots.items():
        by_spot[name][off] = v
    for name, offs in sorted(by_spot.items()):
        d = pickle.load(open(d_dir / f'{name}.pkl', 'rb'))
        real_all = pickle.load(open(d_dir / 'real' / f'{name}.pkl', 'rb'))
        pic_off = next((o for o in sorted(offs, reverse=True) if 'surv' in offs[o]['idx']), max(offs))
        for off, v in sorted(offs.items(), reverse=True):
            cand = real_all[off]['cand']
            ring = d['ring'][-off]
            rp_ = replay(d['level'], d['max_steps'], ring['sim'], {k: cand[i] for k, i in v['idx'].items()}, cfg)
            res = {}
            for k, i in v['idx'].items():
                r = rp_[k]
                rpath, ipath = paths(v['objs']['mario'], rp_['xy0'], r, v['imag'][k])
                n = len(rpath)
                err = np.abs(rpath - ipath[:n]).sum(1)
                split16 = int(np.argmax(err > 16)) if (err > 16).any() else -1
                split48 = int(np.argmax(err > 48)) if (err > 48).any() else -1
                pd_imag = float(np.sum([s['p_dead'] for s in v['imag'][k][:max(1, r['k_end'] + 1)]]))
                cause = ''
                if r['status'] == 1:
                    last = np.asarray(r['traj'][-1]['sprites'], float)
                    near = (last[:, 0] > 0) & (np.abs(last[:, 3]) < 32) & (np.abs(last[:, 4]) < 40)
                    cause = ('enemy ' + ','.join(f'{int(t):02X}' for t in last[near, 1])) if near.any() else 'pit/other'
                res[k] = {'rp': rpath, 'ip': ipath, 'status': r['status'], 'gain': r['gain'], 'pd': float(v['pd'][i]),
                          'spr_real': sprite_pts(rpath, [t['sprites'] for t in r['traj']]),
                          'spr_imag': sprite_pts(ipath, [s['spr'] for s in v['imag'][k]])}
                rows.append({'spot': name, 'level': d['level'], 'off': off, 'plan': k, 'status': r['status'],
                             'k_end': r['k_end'], 'split16': split16, 'split48': split48, 'pd_imag_to_end': pd_imag,
                             'model_pd': float(v['pd'][i]), 'model_gain': float(v['gain'][i]), 'real_gain': r['gain'],
                             'err_end': float(err[-1]), 'cause': cause})
            if off == pic_off:
                title = (f"{name} ({d['level']}, progress {d['progress']:.2f}), {off} decisions before the death: "
                         f"{(real_all[off]['status'] != 1).mean():.0%} of 128 plans survive | numbers = decisions")
                draw(out_dir / f'{name}_m{off}.png', title, np.asarray(v['objs']['tiles_wide']),
                     np.asarray(v['objs']['sprites'], float), v['objs']['mario'], res)
        print(f'  {name} done', flush=True)
    with open(d_dir / f'{Path(a.spots).stem}_rows.json', 'w') as fh:
        json.dump(rows, fh)
    print(f'\n{len(rows)} plans; pictures in {out_dir}')
    print(f'{"spot":32s} off plan   real        model P(d) gain | real gain | Mario split >16 / >48 px at decision | '
          f'imagined P(dead) up to the real end | cause')
    for r in rows:
        print(f"{r['spot']:32s} {r['off']:3d} {r['plan']:4s} {'dies @' + str(r['k_end']) if r['status'] == 1 else 'lives':9s} "
              f"{r['model_pd']:6.2f} {r['model_gain']:5.1f} | {r['real_gain']:5.1f} | {r['split16']:3d} / {r['split48']:3d} | "
              f"{r['pd_imag_to_end']:.2f} | {r['cause']}")
    picks = [r for r in rows if r['plan'] == 'pick' and r['status'] == 1]
    if picks:
        s16 = np.array([r['split16'] for r in picks])
        ke = np.array([r['k_end'] for r in picks])
        print(f"\npicks that die ({len(picks)}): real death at decision {np.median(ke):.0f} (median); imagined Mario "
              f"is > 16 px off by decision {np.median(s16[s16 >= 0]):.0f} (median; never in {(s16 < 0).mean():.0%}), "
              f"before the death in {np.mean((s16 >= 0) & (s16 < ke)):.0%}; imagined P(dead) up to the real death: "
              f"median {np.median([r['pd_imag_to_end'] for r in picks]):.2f}")
        causes = defaultdict(int)
        for r in picks:
            causes[r['cause'].split(' ')[0]] += 1
        print('  causes: ' + ', '.join(f'{k} {v}' for k, v in causes.items()))


if __name__ == '__main__':
    main()
