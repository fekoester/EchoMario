#!/usr/bin/env python
"""Where does a sprite's one-step error come from? (2026-12-10) sprite_stale.py: the imagined sprites are already
~6 px off after ONE decision and the error then grows linearly. Here: real states of held-out recordings, one model
step; for every sprite present before and after in the same slot with the same type, its own movement in level
coordinates (relative movement + Mario's movement) predicted (spr_dpos + mmove) vs real, against two baselines:
'still' (0) and 'const' (keeps its current speed: vx * 8 / 16 px per decision, the game's speeds are 1/16 px per
frame). Split by status, blocked bits, on screen / off screen, distance to Mario, sprite type, and error size;
'jump' = the real movement is > 64 px (a slot re-used by a new sprite of the same type, not physics).

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/sprite_onestep.py \
        runs/smw/obj_f0/models/ospF.npz --data runs/smw/obj_misc/test --misc
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
from arch_diag import load_model
from smw_obj_train import load, state


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--data', default='runs/smw/obj_misc/test')
    p.add_argument('--files', type=int, default=54)
    p.add_argument('--n', type=int, default=300000)
    p.add_argument('--misc', action='store_true')
    a = p.parse_args()
    files = sorted(f for f in Path(a.data).glob('*.npz') if f.stat().st_size)
    files = sorted(np.random.default_rng(0).choice(files, min(a.files, len(files)), replace=False).tolist())
    g = load(files, 'cuda', 8, False, a.misc, False)
    m = load_model(a.weights)
    n = len(g['tr']['cur'])
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:a.n].cuda()
    cols = {k: [] for k in ('err', 'still', 'const', 'rel_err', 'mario_err', 'status', 'blocked', 'type', 'x', 'y',
                            'real', 'ex', 'ey', 'vx', 'vy', 'pvx', 'pvy', 'rvx', 'rvy', 'state_chg')}
    for c in range(0, len(idx), 2048):
        i = idx[c:c + 2048]
        t = {k: v[i] for k, v in g['tr'].items()}
        s = state(g, t['cur'], t['root'], t['sub0'], t['move'], t['prev'])
        with torch.autocast('cuda', dtype=torch.float16):
            o = m(s, t['act'].long())
        o = {k: v.float() for k, v in o.items() if k != 'overflow'}
        cs, ns = s['spr'], g['spr'][t['nxt']].long()
        both = (cs[..., 0] > 0) & (ns[..., 0] > 0) & (cs[..., 1] == ns[..., 1])
        mm_real = t['mmove'].float()[:, None] * 16
        mm_pred = o['mmove'][:, None] * 16
        real = (ns[..., 3:5] - cs[..., 3:5]).float() + mm_real
        pred = o['spr_dpos'] * 16 + mm_pred
        const = cs[..., 5:7].float() * 8 / 16
        e = (pred - real).abs()
        b = both
        cols['err'].append(e.sum(-1)[b])
        cols['ex'].append(e[..., 0][b])
        cols['ey'].append(e[..., 1][b])
        cols['still'].append(real.abs().sum(-1)[b])
        cols['const'].append((const - real).abs().sum(-1)[b])
        cols['rel_err'].append((o['spr_dpos'] * 16 - (ns[..., 3:5] - cs[..., 3:5]).float()).abs().sum(-1)[b])
        cols['mario_err'].append((mm_pred - mm_real).abs().sum(-1).expand_as(b)[b])
        cols['status'].append(cs[..., 2][b])
        cols['blocked'].append(cs[..., 14][b])
        cols['type'].append(cs[..., 1][b])
        cols['x'].append(cs[..., 3][b])
        cols['y'].append(cs[..., 4][b])
        cols['real'].append(real.abs().max(-1).values[b])
        cols['vx'].append(cs[..., 5][b])
        cols['vy'].append(cs[..., 6][b])
        cols['rvx'].append(ns[..., 5][b])
        cols['rvy'].append(ns[..., 6][b])
        cols['pvx'].append((o['spr_vel'][..., 0] * 48)[b])
        cols['pvy'].append((o['spr_vel'][..., 1] * 64)[b])
        cols['state_chg'].append((cs[..., 15] != ns[..., 15])[b])
    r = {k: torch.cat(v).float().cpu().numpy() for k, v in cols.items()}
    err, tot = r['err'], r['err'].sum()

    def row(name, x):
        if x.sum() == 0:
            return
        print(f'  {name:26s} {x.mean():6.1%} {err[x].mean():7.2f} {r["const"][x].mean():7.2f} {r["still"][x].mean():7.2f}'
              f' {np.median(err[x]):6.2f} {(err[x] > 8).mean():6.1%} {err[x].sum() / tot:7.1%}'
              f'   x {r["ex"][x].mean():5.2f} y {r["ey"][x].mean():5.2f}')

    print(f'{Path(a.weights).stem}: {len(err)} sprite steps (same slot + type). Own movement per decision (px, |x|+|y|)')
    print(f'  {"split":26s} {"share":>6s} {"model":>7s} {"const":>7s} {"still":>7s} {"median":>6s} {">8px":>6s} '
          f'{"of err":>7s}')
    row('all', np.ones_like(err, bool))
    jump = r['real'] > 64
    row('jump (slot re-used)', jump)
    ok = ~jump
    row('not jump', ok)
    print(' status:')
    for st, nm in ((8, 'normal'), (9, 'stunned / carryable'), (10, 'kicked'), (11, 'carried'), (2, 'killed, falling'),
                   (3, 'smushed'), (1, 'init')):
        row(f'{st:2d} {nm}', ok & (r['status'] == st))
    row('other', ok & ~np.isin(r['status'], [1, 2, 3, 8, 9, 10, 11]))
    print(' types new to the model (fold 0: never in the obj_misc training files / < 0.1% of the sprite frames):')
    typ0 = r['type'].astype(int)
    row('unseen (BF 64 AF AE 52)', ok & np.isin(typ0, [0xBF, 0x64, 0xAF, 0xAE, 0x52]))
    row('rare (65 3D)', ok & np.isin(typ0, [0x65, 0x3D]))
    row('common', ok & ~np.isin(typ0, [0xBF, 0x64, 0xAF, 0xAE, 0x52, 0x65, 0x3D]))
    print(' blocked bits (normal status):')
    nrm = ok & (r['status'] == 8)
    row('on ground (bit 2)', nrm & ((r['blocked'].astype(int) & 4) > 0))
    row('in air', nrm & ((r['blocked'].astype(int) & 4) == 0))
    row('touching wall (bits 0/1)', nrm & ((r['blocked'].astype(int) & 3) > 0))
    row('state byte changes', nrm & (r['state_chg'] > 0))
    print(' where (normal status):')
    on = (np.abs(r['x']) < 140) & (np.abs(r['y']) < 120)
    row('near Mario (< 48 px)', nrm & (np.abs(r['x']) < 48) & (np.abs(r['y']) < 48))
    row('on screen, not near', nrm & on & ~((np.abs(r['x']) < 48) & (np.abs(r['y']) < 48)))
    row('off screen (|x| > 140 or |y| > 120)', nrm & ~on)
    print(' speed change in reality (normal status):')
    dvx = np.abs(r['rvx'] - r['vx'])
    dvy = np.abs(r['rvy'] - r['vy'])
    row('x speed unchanged', nrm & (dvx == 0))
    row('x speed flips sign (turns)', nrm & (np.sign(r['rvx']) == -np.sign(r['vx'])) & (r['vx'] != 0))
    row('y speed changes > 16', nrm & (dvy > 16))
    print(' predicted next speed error (normal status): '
          f'vx {np.abs(r["pvx"] - r["rvx"])[nrm].mean():.2f}, vy {np.abs(r["pvy"] - r["rvy"])[nrm].mean():.2f} '
          f'(const: vx {dvx[nrm].mean():.2f}, vy {dvy[nrm].mean():.2f}) in 1/16 px per frame')
    print(' Mario\'s own one-step error in the same steps: '
          f'{r["mario_err"][ok].mean():.2f} px; relative-position error {r["rel_err"][ok].mean():.2f} px')
    print(' sprite types with the largest share of the error (normal status):')
    typ = r['type'].astype(int)
    shares = sorted(((err[nrm & (typ == ty)].sum() / tot, ty) for ty in np.unique(typ[nrm])), reverse=True)[:14]
    for _sh, ty in shares:
        row(f'type 0x{ty:02X}', nrm & (typ == ty))


if __name__ == '__main__':
    main()
