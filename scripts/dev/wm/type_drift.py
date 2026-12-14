#!/usr/bin/env python
"""Rollout error of one sprite type vs the others on held-out plans that start with it (2026-12-11).

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/type_drift.py 1C ospF ospR ospH ospHr
"""
import sys
from pathlib import Path

import rocm_fast  # noqa: F401
import torch
from arch_diag import load_model
from smw_obj_model import shift_tiles, step_state
from smw_obj_train import PLAN, hist_state, load

T = int(sys.argv[1], 16)
files = sorted(f for f in Path('runs/smw/obj_misc/test').glob('*.npz'))
g = load(files, 'cuda', 8, False, True, False, hist=8)
pl, tr = g['plans'], g['tr']
plan_tr = torch.full((len(pl['act']), PLAN + 1), -1, dtype=torch.long, device='cuda')
plan_tr[tr['plan'], tr['k']] = torch.arange(len(tr['cur']), device='cuda')
sp0 = g['spr'][pl['root_f']].long()
has = ((sp0[..., 0] > 0) & (sp0[..., 1] == T)).any(1)
sel = torch.nonzero(has)[:, 0][:6000]
print(f'type 0x{T:02X}: {int(has.sum())} plans start with one; using {len(sel)}')
for w in sys.argv[2:]:
    m = load_model(f'runs/smw/obj_f0/models/{w}.npz')
    errs = {k: ([], []) for k in (1, 4, 8)}
    for c in range(0, len(sel), 1024):
        ix = sel[c:c + 1024]
        rf = pl['root_f'][ix]
        tiles0 = g['tiles'][pl['root_t'][ix]].long()
        z0 = torch.zeros(len(ix), dtype=torch.long, device='cuda')
        s = {'mario': g['mario'][rf].float(), 'spr': g['spr'][rf].long(), 'ext': g['ext'][rf].long(), 'clu': g['clu'][rf].long(),
             'bnc': g['bnc'][rf].long(), 'tiles': shift_tiles(tiles0, z0, z0), 'prev': torch.full((len(ix),), 10, device='cuda'),
             'frame': g['frame'][rf].long(), **hist_state(g, pl['hist'][ix])}
        typ0 = s['spr'][..., 1].clone()
        sub0 = s['mario'][:, 2:4] * 16
        move = torch.zeros(len(ix), 2, device='cuda')
        for k in range(8):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                o = m(s, pl['act'][ix, k])
            o = {kk: v.float() for kk, v in o.items() if kk != 'overflow'}
            s, move = step_state(s, o, sub0, move, tiles0, pl['act'][ix, k])
            if k + 1 in errs:
                j = plan_tr[ix, k]
                ok = j >= 0
                j = j.clamp(min=0)
                ns = g['spr'][tr['nxt'][j]].long()
                real_move = tr['move'][j].float() + 16 * tr['mmove'][j].float()
                both = (s['spr'][..., 0] > 0) & (ns[..., 0] > 0) & ok[:, None] & (ns[..., 1] == typ0)
                own = ((s['spr'][..., 3:5].float() + move[:, None]) - (ns[..., 3:5].float() + real_move[:, None])).abs().sum(-1)
                isT = typ0 == T
                errs[k + 1][0].append(own[both & isT])
                errs[k + 1][1].append(own[both & ~isT])
    print(f'  {w:7s} own-position error of type 0x{T:02X} / other sprites (px): ' + ', '.join(
        f'k={k}: {torch.cat(a).mean():.1f} / {torch.cat(b).mean():.1f}' for k, (a, b) in errs.items()))
