#!/usr/bin/env python
"""What is around Mario when the world model misses a near death on held-out levels? (GPU, ~/venvs/rocm)

For every branch point of the held-out test set: did a plan die within 8 decisions, and did the model see it coming
(P(dead by 8) > 0.5 for that plan)? For missed vs caught deaths, the share of situations whose newest context frame has
each channel (solid, slope, water, enemy, projectile, ...) in the 9 x 9 cells around the grid centre, next to how
common the channel is in the training data.

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/dev/wm/miss_context.py WEIGHTS.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from smw_wm_train import scan, to_gpu
from smw_world_model import WorldModel

dev = 'cuda'
z = np.load(sys.argv[1], allow_pickle=True)
model = WorldModel(**json.loads(str(z['kw']))).to(dev).eval()
model.load_state_dict({n[2:]: torch.from_numpy(z[n]) for n in z.files if n.startswith('w:')})
book = z['book']
lut = np.zeros(1 << 13, np.uint8)
lut[book] = np.arange(len(book))
VS = torch.tensor([48.0, 64.0], device=dev)


@torch.inference_mode()
def predict(g):
    """P(dead by decision k) for every plan: (G, P, K) (as diag_test.py)."""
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
        out.append(st.float().softmax(-1)[..., 1].cpu())
    return torch.cat(out).numpy()


NAMES = ('solid', 'platform', 'slope', 'water', 'climb', 'hazard', 'coin', 'enemy_stompable', 'enemy_harmful',
         'platform_sprite', 'item', 'projectile', 'goal')
ROWS, COLS = 22, 28
r0, c0 = ROWS // 2 - 4, COLS // 2 - 4


def near(code_rows: np.ndarray) -> np.ndarray:
    """codes (n, cells) -> (n, 13) bool: channel present in the 9 x 9 window around the centre."""
    pat = book[code_rows.reshape(-1, ROWS, COLS)[:, r0:r0 + 9, c0:c0 + 9]].astype(np.int64)
    return np.stack([((pat >> b) & 1).any((1, 2)) for b in range(13)], 1)


data = Path('runs/smw/wm_f0')
out = {}
for name, files in (('train', sorted((data / 'train').glob('*.npz'))[::8]), ('test', sorted((data / 'test').glob('*.npz')))):
    sc = [scan(f) for f in files]
    g = to_gpu(files, [(n_f, n_b) for _, n_f, n_b in sc], lut, dev, 16)
    newest = g['ctx'][:, -1]
    ch = near(g['code'][newest].cpu().numpy())
    if name == 'train':
        out['train'] = ch.mean(0)
    else:
        pd = predict(g)
        st = g['st'].cpu().numpy()
        dead8 = (st[..., 7] == 1)  # (G, P)
        caught = dead8 & (pd[..., 7] > 0.5)
        missed = dead8 & ~(pd[..., 7] > 0.5)
        gm, gc = missed.any(1), caught.any(1) & ~missed.any(1)
        out['missed'], out['caught'], out['all test'] = ch[gm].mean(0), ch[gc].mean(0), ch.mean(0)
        print(f'held-out branch points {len(ch)}: with a missed near death {gm.sum()}, only caught ones {gc.sum()}')
    del g
    torch.cuda.empty_cache()
print(f"{'channel near Mario':18s} {'train':>7s} {'test':>7s} {'caught':>7s} {'missed':>7s}  missed/caught")
for i, n in enumerate(NAMES):
    print(f"{n:18s} {out['train'][i]:7.3f} {out['all test'][i]:7.3f} {out['caught'][i]:7.3f} {out['missed'][i]:7.3f}  "
          f"{out['missed'][i] / max(out['caught'][i], 1e-3):6.2f}")
