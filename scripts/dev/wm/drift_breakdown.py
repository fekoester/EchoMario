#!/usr/bin/env python
"""Where do the big imagination misses come from? (2026-12-10) Rolls held-out plans out for K decisions with a model
(as arch_diag.py) and tags every plan by its situation; per tag: share of plans, mean Mario error after K decisions,
and its share of the worst 10% (the tail that dominates the mean). Tags:
  sprite_near   a sprite within 4 tiles of Mario at the start
  in_air        Mario in the air at the start
  jumps         the plan has a jump button among its first K decisions
  btn_changes   the plan changes button 3+ times in its first K decisions
  sprite_event  a sprite near Mario (< 3 tiles) changed status or vanished in reality during the K decisions
  powerdown     Mario's power-up got smaller in reality (hit)
  off_window    reality: Mario left the start window's area (terrain cells unknown without --wide)
  water / climb / yoshi   Mario's flags at the start

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/drift_breakdown.py runs/smw/obj_f0/models/ospB.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
from arch_diag import load_model
from smw_obj_model import shift_tiles, step_state
from smw_obj_train import PLAN, load

JUMP = torch.tensor([3, 4, 5, 7])


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--data', default='runs/smw/obj_f0/test')
    p.add_argument('--files', type=int, default=30)
    p.add_argument('--k', type=int, default=8)
    p.add_argument('--plans', type=int, default=20000)
    p.add_argument('--wide', action='store_true')
    p.add_argument('--lflags', action='store_true', help='load the level flags (models with --level-flags)')
    a = p.parse_args()
    files = sorted(Path(a.data).glob('*.npz'))
    files = sorted(np.random.default_rng(0).choice(files, min(a.files, len(files)), replace=False).tolist())
    g = load(files, 'cuda', 8, a.wide, False, a.lflags)
    m = load_model(a.weights)
    pl, tr = g['plans'], g['tr']
    plan_tr = torch.full((len(pl['act']), PLAN + 1), -1, dtype=torch.long, device='cuda')
    plan_tr[tr['plan'], tr['k']] = torch.arange(len(tr['cur']), device='cuda')
    sel = torch.randperm(len(pl['act']), generator=torch.Generator().manual_seed(0))[:a.plans].cuda()
    K = a.k
    errs, tags = [], {t: [] for t in ('sprite_near', 'in_air', 'jumps', 'btn_changes', 'sprite_event', 'powerdown',
                                      'off_window', 'water', 'climb', 'yoshi')}
    for c in range(0, len(sel), 1024):
        ix = sel[c:c + 1024]
        j_end = plan_tr[ix, K - 1]
        ok = j_end >= 0  # the real plan still running after K decisions
        ix = ix[ok]
        if not len(ix):
            continue
        rf, tiles0 = pl['root_f'][ix], g['tiles'][pl['root_t'][ix]].long()
        s = {'mario': g['mario'][rf].float(), 'spr': g['spr'][rf].long(), 'ext': g['ext'][rf].long(),
             'clu': g['clu'][rf].long(), 'bnc': g['bnc'][rf].long(),
             'tiles': shift_tiles(tiles0, z0 := torch.zeros(len(ix), dtype=torch.long, device='cuda'), z0),
             'prev': torch.full((len(ix),), 10, dtype=torch.long, device='cuda'),
             **({'lflags': g['lflags'][rf].float()} if 'lflags' in g else {})}
        start = {k: v.clone() for k, v in s.items()}
        sub0 = s['mario'][:, 2:4] * 16
        move = torch.zeros(len(ix), 2, device='cuda')
        for k in range(K):
            with torch.autocast('cuda', dtype=torch.float16):
                o = m(s, pl['act'][ix, k])
            s, move = step_state(s, {kk: v.float() for kk, v in o.items()}, sub0, move, tiles0, pl['act'][ix, k])
        t = {kk: v[plan_tr[ix, K - 1]] for kk, v in tr.items()}
        real = t['move'].float() + 16 * t['mmove'].float()
        errs.append((move - real).abs().sum(-1))
        sp0 = start['spr']
        near0 = (sp0[..., 0] > 0) & (sp0[..., 3].abs() < 64) & (sp0[..., 4].abs() < 64)
        tags['sprite_near'].append(near0.any(1))
        tags['in_air'].append(start['mario'][:, 9] > 0.5)
        acts = pl['act'][ix, :K]
        tags['jumps'].append(torch.isin(acts, JUMP.cuda()).any(1))
        tags['btn_changes'].append((acts[:, 1:] != acts[:, :-1]).sum(1) >= 3)
        ev = torch.zeros(len(ix), dtype=torch.bool, device='cuda')
        pdown = torch.zeros(len(ix), dtype=torch.bool, device='cuda')
        p0 = start['mario'][:, 4:8].argmax(1)
        for k in range(K):
            jk = plan_tr[ix, k]
            nx = tr['nxt'][jk.clamp(min=0)]
            spk = g['spr'][nx].long()
            changed = (spk[..., 0] != sp0[..., 0]) | (spk[..., 2] != sp0[..., 2])
            ev |= (changed & near0).any(1) & (jk >= 0)
            pk = g['mario'][nx].float()[:, 4:8].argmax(1)
            pdown |= (pk < p0) & (jk >= 0)
        tags['sprite_event'].append(ev)
        tags['powerdown'].append(pdown)
        tot = sub0 + real
        dc = torch.div(tot[:, 0], 16, rounding_mode='floor')
        dr = torch.div(tot[:, 1], 16, rounding_mode='floor')
        tags['off_window'].append((dc > 15) | (dc < -4) | (dr.abs() > 6))
        tags['water'].append(start['mario'][:, 12] > 0.5)
        tags['climb'].append(start['mario'][:, 11] > 0.5)
        tags['yoshi'].append(start['mario'][:, 15] > 0.5)
    e = torch.cat(errs).cpu().numpy()
    tail = e >= np.percentile(e, 90)
    print(f'{Path(a.weights).stem}{" (wide)" if a.wide else ""}: {len(e)} plans, Mario error after {K} decisions: mean '
          f'{e.mean():.1f}, median {np.median(e):.1f}, 90% {np.percentile(e, 90):.1f} px')
    print(f'  {"tag":13s} {"plans":>7s} {"mean err":>9s} {"median":>7s} | share of worst 10% (vs share of plans)')
    for name, v in tags.items():
        x = torch.cat(v).cpu().numpy()
        if x.sum() == 0:
            continue
        print(f'  {name:13s} {x.mean():7.1%} {e[x].mean():9.1f} {np.median(e[x]):7.1f} | {x[tail].mean():6.1%} '
              f'(x{x[tail].mean() / max(x.mean(), 1e-9):.1f}) | without: mean {e[~x].mean():.1f}')


if __name__ == '__main__':
    main()
