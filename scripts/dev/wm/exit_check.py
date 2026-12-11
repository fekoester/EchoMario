#!/usr/bin/env python
"""Does the model foresee goals / exits (pipes, doors)? (2026-12-11) Recorded held-out plans (obj_misc/test) imagined
for 30 decisions; the model's P(goal or exit by 30) for plans that really end in one vs the rest (AUC, means), split
by whether the plan starts with up / down (pipes, doors) or not (mostly the goal tape).

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/exit_check.py ospF ospFR ospH
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401
import torch
from arch_diag import load_model
from death_model import auc
from smw_obj_model import shift_tiles, step_state
from smw_obj_train import PLAN, hist_state, load


@torch.no_grad()
def main() -> None:
    files = sorted(f for f in Path('runs/smw/obj_misc/test').glob('*.npz'))
    g = load(files, 'cuda', 8, False, True, False, hist=8)
    pl = g['plans']
    st = pl['st']
    ex = (st == 2).any(1)
    ud = torch.isin(pl['act'][:, 0], torch.tensor([8, 9], device='cuda'))
    sel = torch.cat([torch.nonzero(ex)[:, 0], torch.nonzero(~ex)[:, 0][torch.randperm(int((~ex).sum()))[:20000].cuda()]])
    print(f'{int(ex.sum())} held-out plans end in a goal / exit ({int((ex & ud).sum())} of them start with up / down); '
          f'{len(sel)} imagined')
    for w in sys.argv[1:]:
        m = load_model(f'runs/smw/obj_f0/models/{w}.npz')
        pg = []
        for c in range(0, len(sel), 1024):
            ix = sel[c:c + 1024]
            rf = pl['root_f'][ix]
            tiles0 = g['tiles'][pl['root_t'][ix]].long()
            z0 = torch.zeros(len(ix), dtype=torch.long, device='cuda')
            s = {'mario': g['mario'][rf].float(), 'spr': g['spr'][rf].long(), 'ext': g['ext'][rf].long(),
                 'clu': g['clu'][rf].long(), 'bnc': g['bnc'][rf].long(), 'tiles': shift_tiles(tiles0, z0, z0),
                 'prev': torch.full((len(ix),), 10, device='cuda'), 'frame': g['frame'][rf].long(),
                 **hist_state(g, pl['hist'][ix])}
            sub0 = s['mario'][:, 2:4] * 16
            move = torch.zeros(len(ix), 2, device='cuda')
            alive = torch.ones(len(ix), device='cuda')
            goal = torch.zeros(len(ix), device='cuda')
            for k in range(PLAN):
                with torch.autocast('cuda', dtype=torch.float16):
                    o = m(s, pl['act'][ix, k])
                o = {kk: v.float() for kk, v in o.items() if kk != 'overflow'}
                pr = o['status'].softmax(-1)
                goal = goal + alive * pr[:, 2]
                alive = alive * pr[:, 0]
                s, move = step_state(s, o, sub0, move, tiles0, pl['act'][ix, k])
            pg.append(goal)
        p = torch.cat(pg).cpu().numpy()
        e, u = ex[sel].cpu().numpy(), ud[sel].cpu().numpy()
        print(f'  {w:7s} P(goal/exit): real exits {p[e].mean():.2f} (up/down-start {p[e & u].mean():.2f}, other '
              f'{p[e & ~u].mean():.2f}) vs no exit {p[~e].mean():.3f} | AUC all {auc(p[e], p[~e]):.3f}, up/down-start '
              f'{auc(p[e & u], p[~e & u]):.3f}')


if __name__ == '__main__':
    main()
