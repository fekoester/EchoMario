#!/usr/bin/env python
"""Where does a world model fail on the held-out levels? (GPU, ~/venvs/rocm)

For every plan of the test set (smw_wm_collect.py data on the held-out levels): predicted P(dead by decision k) vs
what happened, split by how Mario died (a fall: he dropped more than 3 tiles in the decision he died in; otherwise
an enemy / hazard contact), by when (decision of death), and by level. Prints recall at P > 0.5 for the deaths,
false alarms among the survivors, and the Brier score; the same for the validation set (known levels) next to it.

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/dev/wm/diag_test.py runs/smw/wm_f0/models/wm_op1.npz
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from smw_wm_train import scan, to_gpu
from smw_world_model import PLAN, WorldModel

dev = 'cuda'
z = np.load(sys.argv[1], allow_pickle=True)
model = WorldModel(**json.loads(str(z['kw']))).to(dev).eval()
model.load_state_dict({n[2:]: torch.from_numpy(z[n]) for n in z.files if n.startswith('w:')})
book = z['book']
lut = np.zeros(1 << 13, np.uint8)
lut[book] = np.arange(len(book))
VS = torch.tensor([48.0, 64.0], device=dev)
data = Path(sys.argv[2] if len(sys.argv) > 2 else 'runs/smw/wm_f0')
files = sorted((data / 'train').glob('*.npz'))
rng = np.random.default_rng(0)
is_val = rng.random(len(files)) < 0.04  # the trainer's split (without --extra)
sets = {'known (val)': [f for f, v in zip(files, is_val) if v], 'unseen (test)': sorted((data / 'test').glob('*.npz'))}
levels = {k: [] for k in sets}
for k, fs in sets.items():
    for f in fs:
        n = len(np.load(f)['status']) // 8
        levels[k] += [f.name.split('~')[0]] * n


@torch.inference_mode()
def predict(g):
    out = []
    n = len(g['ctx'])
    for s in range(0, n, 64):
        gi = torch.arange(s, min(s + 64, n), device=dev)
        u, inv = torch.unique(g['ctx'][gi], return_inverse=True)
        nu = len(u)
        size = -(-nu // 128) * 128 if nu <= 2048 else -(-nu // 1024) * 1024
        u = torch.cat([u, u[-1:].expand(size - nu)])
        with torch.autocast('cuda', dtype=torch.float16):
            tok = model.enc(g['code'][u].long(), g['vel'][u.cpu()].to(dev).float() / VS, g['sc'][u].float(),
                            maps=model.spatial)
            sp = None
            if model.spatial:
                tok, fmap = tok
                sp = model.spatial_tokens(fmap[inv[:, -1]])
            st, _ = model.heads(model(tok[inv], g['act'][gi], sp))
        out.append(st.float().softmax(-1)[..., 1].cpu())  # P(dead by k): (G, P, K)
    return torch.cat(out).numpy()


for name, fs in sets.items():
    sc = [scan(f) for f in fs]
    g = to_gpu(fs, [(n_f, n_b) for _, n_f, n_b in sc], lut, dev, 16)
    pd = predict(g)
    st = g['st'].cpu().numpy()
    dy = g['mot'][..., 2].cpu().numpy()  # tiles, + = down
    dead = st == 1
    died_at = np.where(dead.any(-1), dead.argmax(-1), -1)  # (G, P)
    fall = np.zeros_like(died_at, bool)
    gg, pp = np.nonzero(died_at >= 0)
    k = died_at[gg, pp]
    prev = np.where(k > 0, dy[gg, pp, np.maximum(k - 1, 0)], 0)
    fall[gg, pp] = dy[gg, pp, k] - prev > 3
    p30, d30 = pd[..., -1], dead[..., -1]
    print(f'== {name}: {d30.size} plans, {d30.mean():.3f} die within 4 s ({fall.sum() / max(1, d30.sum()):.2f} of them falls)')
    print(f'   Brier {((p30 - d30) ** 2).mean():.3f}; deaths caught (P>0.5): {(p30[d30] > 0.5).mean():.3f}; '
          f'false alarms among survivors: {(p30[~d30] > 0.5).mean():.3f}')
    for lab, msk in (('falls', fall & d30), ('enemy / hazard', ~fall & d30)):
        print(f'   {lab:15s} n {msk.sum():6d}  caught {(p30[msk] > 0.5).mean():.3f}  mean P {p30[msk].mean():.3f}')
    for lo, hi in ((0, 2), (2, 8), (8, 30)):
        msk = (died_at >= lo) & (died_at < hi)
        kk = min(hi, PLAN) - 1
        print(f'   died in decisions {lo + 1:2d}-{hi:2d}: n {msk.sum():6d}  caught by then {(pd[..., kk][msk] > 0.5).mean():.3f}')
    by = defaultdict(list)
    for lv, row_p, row_d in zip(levels[name], p30, d30):
        by[lv].append((((row_p - row_d) ** 2).mean(), row_d.mean(), ((row_p > 0.5) == row_d).mean()))
    worst = sorted(by.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]]))[:6]
    print('   worst levels (Brier, death rate, accuracy): ' + ', '.join(
        f'{lv} {np.mean([x[0] for x in v]):.2f}/{np.mean([x[1] for x in v]):.2f}/{np.mean([x[2] for x in v]):.2f}'
        for lv, v in worst))
    del g
    torch.cuda.empty_cache()
