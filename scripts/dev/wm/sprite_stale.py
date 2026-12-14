#!/usr/bin/env python
"""Are imagined sprites wrong because some of their inputs freeze? (2026-12-10) In a rollout step_state updates a
sprite's presence, type, status, position, speed and facing from the model, but holds the other inputs the model
reads at their start values: the blocked-by-terrain bits ($1588: on ground / wall / ceiling), the state byte ($C2)
and the three timers ($1540, $154C, $1558). Same held-out plans rolled out three ways:
  plain    as the planner does
  fields   the real blocked bits, state byte and timers written into every imagined sprite whose slot is present in
           reality (an oracle for exactly the frozen inputs)
  +tweak   also the real type properties (tweakers, fields 8-13: wrong for a slot that a new sprite took over)
Reports how often the frozen fields really change, and Mario drift / sprite drift (relative to Mario, as
arch_diag.py) / the sprites' own position error (in level coordinates: without Mario's error) after k decisions,
for all sprites and for those within 64 px of Mario at the start.

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/sprite_stale.py \
        runs/smw/obj_f0/models/ospF.npz --data runs/smw/obj_misc/test --misc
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

KS = (1, 2, 4, 8, 16)
FIELDS = {'plain': None, 'fields': slice(14, 19), '+tweak': slice(8, 19)}


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--data', default='runs/smw/obj_misc/test')
    p.add_argument('--files', type=int, default=54)
    p.add_argument('--plans', type=int, default=8000)
    p.add_argument('--misc', action='store_true', help='data with the extra RAM fields (models with --frame-input)')
    a = p.parse_args()
    files = sorted(f for f in Path(a.data).glob('*.npz') if f.stat().st_size)
    files = sorted(np.random.default_rng(0).choice(files, min(a.files, len(files)), replace=False).tolist())
    g = load(files, 'cuda', 8, False, a.misc, False)
    m = load_model(a.weights)
    pl, tr = g['plans'], g['tr']
    n_pl = len(pl['act'])
    plan_tr = torch.full((n_pl, PLAN + 1), -1, dtype=torch.long, device='cuda')
    plan_tr[tr['plan'], tr['k']] = torch.arange(len(tr['cur']), device='cuda')
    sel = torch.randperm(n_pl, generator=torch.Generator().manual_seed(0))[:a.plans].cuda()
    print(f'{Path(a.weights).stem}: {len(files)} files, {n_pl} plans, {len(sel)} rolled out', flush=True)
    res = {v: {k: {n: [] for n in ('mario', 'spr', 'own', 'spr_near', 'own_near')} for k in KS} for v in FIELDS}
    chg = {k: {n: [] for n in ('blocked', 'state', 'timers')} for k in KS}
    for variant, fs in FIELDS.items():
        for c in range(0, len(sel), 1024):
            ix = sel[c:c + 1024]
            tiles0 = g['tiles'][pl['root_t'][ix]].long()
            rf = pl['root_f'][ix]
            z0 = torch.zeros(len(ix), dtype=torch.long, device='cuda')
            s = {'mario': g['mario'][rf].float(), 'spr': g['spr'][rf].long(), 'ext': g['ext'][rf].long(),
                 'clu': g['clu'][rf].long(), 'bnc': g['bnc'][rf].long(), 'tiles': shift_tiles(tiles0, z0, z0),
                 'prev': torch.full((len(ix),), 10, dtype=torch.long, device='cuda'),
                 **({'frame': g['frame'][rf].long()} if 'frame' in g else {})}
            sp0 = s['spr'].clone()
            near0 = (sp0[..., 0] > 0) & (sp0[..., 3].abs() < 64) & (sp0[..., 4].abs() < 64)
            sub0 = s['mario'][:, 2:4] * 16
            move = torch.zeros(len(ix), 2, device='cuda')
            for k in range(max(KS)):
                with torch.autocast('cuda', dtype=torch.float16):
                    o = m(s, pl['act'][ix, k])
                o = {kk: v.float() for kk, v in o.items() if kk != 'overflow'}
                s, move = step_state(s, o, sub0, move, tiles0, pl['act'][ix, k])
                j = plan_tr[ix, k]
                ok = j >= 0
                j = j.clamp(min=0)
                ns = g['spr'][tr['nxt'][j]].long()
                both = (s['spr'][..., 0] > 0) & (ns[..., 0] > 0) & ok[:, None]
                if fs is not None:  # oracle for the frozen inputs
                    s['spr'][..., fs] = torch.where(both[..., None], ns[..., fs], s['spr'][..., fs])
                if k + 1 in KS:
                    real_move = tr['move'][j].float() + 16 * tr['mmove'][j].float()
                    r = res[variant][k + 1]
                    r['mario'].append((move - real_move).abs().sum(-1)[ok])
                    rel = (s['spr'][..., 3:5] - ns[..., 3:5]).abs().sum(-1).float()
                    own = ((s['spr'][..., 3:5].float() + move[:, None]) - (ns[..., 3:5].float() + real_move[:, None])
                           ).abs().sum(-1)
                    r['spr'].append(rel[both])
                    r['own'].append(own[both])
                    r['spr_near'].append(rel[both & near0])
                    r['own_near'].append(own[both & near0])
                    if variant == 'plain':
                        stay = both & (sp0[..., 0] > 0) & (sp0[..., 1] == ns[..., 1])
                        chg[k + 1]['blocked'].append((ns[..., 14] != sp0[..., 14])[stay].float())
                        chg[k + 1]['state'].append((ns[..., 15] != sp0[..., 15])[stay].float())
                        chg[k + 1]['timers'].append(((ns[..., 16:19] > 0) != (sp0[..., 16:19] > 0)).any(-1)[stay]
                                                    .float())
    print('\nshare of sprites (same slot and type as at the start) whose frozen field has really changed after k decisions:')
    for k in KS:
        print(f'  k={k:2d}: ' + ', '.join(f'{n} {torch.cat(v).mean():.0%}' for n, v in chg[k].items()))
    print('\nmean error (px) after k decisions | plain / fields / +tweak')
    for n in ('mario', 'spr', 'own', 'spr_near', 'own_near'):
        print(f'  {n:9s} ' + ' | '.join(
            f'k={k}: ' + ' / '.join(f'{torch.cat(res[v][k][n]).mean():.1f}' for v in FIELDS) for k in KS))


if __name__ == '__main__':
    main()
