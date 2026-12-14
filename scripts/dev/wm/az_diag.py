#!/usr/bin/env python
"""Why does the proposal network overfit? (2026-12-13; v1-v3: training-level CE 2.17 -> 1.41, held-out CE 2.67 ->
3.63, worse than a uniform guess, log 19 = 2.94.) On the self-play data so far:
  1. baselines on the held-out decisions: uniform, the training levels' button frequencies, 'repeat the previous
     button' (fitted), the floor (the targets' own entropy);
  2. how new the held-out levels are to the network: tile numbers (Map16) and sprite types never seen in training;
  3. how many truly different situations there are: share of consecutive decisions with the same target button;
  4. learning curves from scratch (training CE / held-out CE every 50 steps) for input ablations: all inputs, no tiles,
     no sprite types, Mario + previous button only.

    env -u HSA_OVERRIDE_GFX_VERSION PYTHONPATH=scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/az_diag.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from az_net import N_BTN, PolicyNet
from az_train import cat, load_file, to

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/smw/az')
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
trf = sorted(f for f in (root / 'train').glob('*.npz') if not f.name.endswith('.tmp.npz'))
tef = sorted(f for f in (root / 'eval').glob('v*/*.npz') if not f.name.endswith('.tmp.npz'))
tr, te = cat([load_file(f, 1.0) for f in trf]), cat([load_file(f, 1.0) for f in tef])
print(f'{len(trf)} training segments ({len(tr[1])} decisions), {len(tef)} held-out segments ({len(te[1])} decisions)')


def ce(p, t):
    return float(-(t * torch.log(p.clamp_min(1e-9))).sum(-1).mean())


# 1. baselines
H = lambda t: float(-(t * torch.log(t.clamp_min(1e-12))).sum(-1).mean())  # noqa: E731
marg = tr[1].mean(0)
print('\n1. held-out baselines (cross-entropy to the search target; lower = better)')
print(f'   floor (targets\' own entropy)   train {H(tr[1]):.3f}   held-out {H(te[1]):.3f}')
print(f'   uniform                         {np.log(N_BTN):.3f}')
print(f'   training button frequencies     train {ce(marg.expand_as(tr[1]), tr[1]):.3f}   held-out '
      f'{ce(marg.expand_as(te[1]), te[1]):.3f}')
best = None
for q in np.linspace(0.05, 0.95, 19):
    def rule(prev):
        p = (1 - q) * marg.expand(len(prev), N_BTN).clone()
        p[torch.arange(len(prev)), prev] += q
        return p
    c = ce(rule(tr[0]['prev']), tr[1])
    if best is None or c < best[0]:
        best = (c, q, ce(rule(te[0]['prev']), te[1]))
print(f'   repeat previous button (p {best[1]:.2f}) train {best[0]:.3f}   held-out {best[2]:.3f}')
print(f'   target button = previous button: train {float((tr[2] == tr[0]["prev"]).float().mean()):.2f}, held-out '
      f'{float((te[2] == te[0]["prev"]).float().mean()):.2f}')

# 2. novelty
tile_tr = set(np.unique(tr[0]['tiles'].numpy()).tolist())
tt = te[0]['tiles'].numpy()
new_cells = ~np.isin(tt, list(tile_tr))
print('\n2. how new the held-out levels are')
print(f'   tile numbers: {len(tile_tr)} distinct in training; held-out cells with a number never seen in training '
      f'{new_cells.mean():.3f}, decisions with any such cell {new_cells.reshape(len(tt), -1).any(1).mean():.2f}')
st_tr = set(np.unique(tr[0]['s_type'][tr[0]['s_mask']].numpy()).tolist())
sm, stt = te[0]['s_mask'].numpy(), te[0]['s_type'].numpy()
new_spr = sm & ~np.isin(stt, list(st_tr))
print(f'   sprite types: {len(st_tr)} in training; held-out sprites of a type never seen in training '
      f'{new_spr.sum() / max(1, sm.sum()):.3f}, decisions with one {new_spr.any(1).mean():.2f}')
# how level-specific the tile numbers are: training tile numbers that occur on only one training level
lv_of = []
for f in trf:
    z = np.load(f)
    lv_of += [str(z['meta'])] * len(z['chosen'])
levels = np.array([__import__('json').loads(m)['level'] for m in lv_of])
per_tile = {}
for lv in np.unique(levels):
    for t in np.unique(tr[0]['tiles'][levels == lv].numpy()):
        per_tile.setdefault(int(t), set()).add(lv)
one = sum(1 for s in per_tile.values() if len(s) == 1)
print(f'   training tile numbers seen on one level only: {one} of {len(per_tile)} ({len(np.unique(levels))} levels)')

# 3. independence
same = (tr[2][1:] == tr[2][:-1]).float().mean()
print(f'\n3. consecutive training decisions with the same search button: {float(same):.2f}')


# 4. learning curves
def run(name, mask):
    def m(f):
        f = dict(f)
        if 'tiles' in mask:
            f['tiles'] = torch.zeros_like(f['tiles'])
        if 'stype' in mask:
            f['s_type'] = torch.zeros_like(f['s_type'])
            f['e_type'] = torch.zeros_like(f['e_type'])
            f['c_type'] = torch.zeros_like(f['c_type'])
        if 'objects' in mask:
            for k in ('s_num', 'e_num', 'c_num'):
                f[k] = torch.zeros_like(f[k])
            f['s_mask'] = torch.zeros_like(f['s_mask'])
            f['e_type'] = torch.zeros_like(f['e_type'])
            f['c_type'] = torch.zeros_like(f['c_type'])
        return f
    torch.manual_seed(0)
    net = PolicyNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    g, t = to(m(tr[0]), dev), tr[1].to(dev)
    gt, tt_ = to(m(te[0]), dev), te[1].to(dev)
    n = len(t)
    curve = []
    for step in range(1, 1501):
        net.train()
        idx = torch.randint(0, n, (512,), device=dev)
        loss = -(t[idx] * F.log_softmax(net({k: x[idx] for k, x in g.items()}), -1)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step in (25, 50):
            net.eval()
            with torch.no_grad():
                a = float(-(t * F.log_softmax(net(g), -1)).sum(-1).mean())
                b = float(-(tt_ * F.log_softmax(net(gt), -1)).sum(-1).mean())
            curve.append((step, a, b))
    bi = min(curve, key=lambda c: c[2])
    print(f'   {name:28s} ' + ' '.join(f'{s}:{a:.2f}/{b:.2f}' for s, a, b in curve[::3]) +
          f'  | best held-out {bi[2]:.3f} at step {bi[0]}')


print('\n4. learning curves from scratch (step: training CE / held-out CE)')
run('all inputs', ())
run('no tiles', ('tiles',))
run('no object types', ('stype',))
run('no tiles, no object types', ('tiles', 'stype'))
run('Mario + previous button only', ('tiles', 'objects'))
