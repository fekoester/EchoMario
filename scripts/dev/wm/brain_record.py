#!/usr/bin/env python
"""What the world-model player sees, thinks and does, per decision (2026-12-14; stage 1 of brain_video.py).

The best world-model player (object world model + model-predictive control + "unknown = dangerous", optionally after
learning from its own attempts) plays one level with one emulator process, as smw_wm_play.py --obj does (128
candidate plans: shifted best + 8 mutations + every button held + sticky random plans; death cost 20, gain cap 27).
Per decision it keeps:
  input      the objects the model gets (kind, slot, type, position relative to Mario, unknown = rare in training),
             the terrain window (22 x 28 Map16 tile ids around Mario) and Mario's state;
  activity   the transformer's hidden state of every token after each of its 6 layers (one forward pass on the real
             state with the chosen button), and where the Mario token looks (attention, mean over heads, per layer:
             over the tokens and the 42 terrain patches);
  imagined   the chosen plan and the next best --alts: Mario's imagined movement and P(dead) per decision (with the
             unknown-territory hazard, as the planner values them), and the imagined sprites of the chosen plan;
  decision   value / P(dead) / ground of all 128 candidates, the chosen button.
Output: a pickle read by brain_video.py (RAM-derived numbers only, no images; still keep it out of git).

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/brain_record.py \\
        runs/smw/attempts/models/Lft5.npz --own runs/smw/attempts/own/r1,...,r5 --attempt 6 \\
        --level YoshiIsland1 --noop 20 --out runs/smw/videos/brain/YI1_20_a6.pkl
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import secrets
import subprocess
import time
from collections import deque
from contextlib import contextmanager
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
import torch.nn.functional as F
from smw_obj_model import N_SLOT, step_state
from smw_wm_play import N_ACT, PLAN, ObjPlanner, novelty_rule

KIND_OF_SLOT = ['spr'] * 12 + ['ext'] * 10 + ['clu'] * 20 + ['bnc'] * 4
SLOT_OFF = {'spr': 0, 'ext': 12, 'clu': 22, 'bnc': 42}


@contextmanager
def capture_attention(store: list):
    """Inside: every scaled_dot_product_attention call also computes its weights explicitly (batch 1, the planner's
    non-kernel path) and appends them to store as (heads, L, L + terrain) float32."""
    orig = F.scaled_dot_product_attention

    def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, **kw):
        sc = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        if attn_mask is not None:
            sc = sc.masked_fill(~attn_mask, float('-inf'))
        store.append(sc.softmax(-1)[0].cpu().numpy())
        return orig(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kw)

    F.scaled_dot_product_attention = sdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig


@torch.inference_mode()
def brain(model, ctx: dict, button: int) -> dict:
    """One forward pass on the real state with the chosen button: per layer the hidden state of every token (fp16) and
    the Mario token's attention; the token list (kind, slot) in the model's packed order."""
    s = {k: v for k, v in ctx.items() if k != 'tiles0'}
    hid: list = []
    hooks = [blk.register_forward_hook(lambda _m, _i, o: hid.append(o.float().cpu().numpy().astype(np.float16)))
             for blk in model.blocks]
    att: list = []
    try:
        with capture_attention(att):
            model(s, torch.tensor([button], device=s['mario'].device))
    finally:
        for h in hooks:
            h.remove()
    pres = torch.cat([s['spr'][..., 0] > 0, s['ext'][..., 0] > 0, s['clu'][..., 0] > 0, s['bnc'][..., 0] > 0], 1)[0]
    slots = [int(i) for i in torch.nonzero(pres).flatten()]
    tokens = [('mario', -1), ('button', -1)] + [('spawn', k) for k in range(4)] + [(KIND_OF_SLOT[i], i) for i in slots]
    return {'tokens': tokens, 'hidden': np.stack(hid),  # (layers, T, d)
            'att_mario': np.stack([a[:, 0].mean(0) for a in att]).astype(np.float32)}  # (layers, T + 42)


@torch.inference_mode()
def imagine(pl: ObjPlanner, model, ctx: dict, plans: torch.Tensor) -> dict:
    """The imagined futures of a few plans: Mario's movement (px), P(dead) per decision incl. the unknown-territory
    hazard (as the planner values them), the hazard alone, and the imagined sprites of the first plan."""
    n = len(plans)
    s = {k: v.expand(n, *v.shape[1:]).clone() for k, v in ctx.items()}
    tiles0 = s.pop('tiles0') if 'tiles0' in s else s['tiles']
    sub0 = s['mario'][:, 2:4] * 16
    move = torch.zeros(n, 2, device=plans.device)
    alive = torch.ones(n, device=plans.device)
    start_unk = pl.unknown_at_start(s) if pl.unk is not None else None
    mv, pdead, haz, spr = [], [], [], []
    for k in range(PLAN):
        o = model(s, plans[:, k])
        o = {kk: v.float() for kk, v in o.items() if kk != 'overflow'}
        pr = o['status'].softmax(-1)
        d = alive * pr[:, 1]
        alive = alive * pr[:, 0]
        s, move = step_state(s, o, sub0, move, tiles0, plans[:, k])
        h = pl.hazard(s, move, start_unk) if pl.unk is not None else torch.zeros_like(alive)
        haz.append(alive * h)
        pdead.append(d + alive * h)
        alive = alive * (1 - h)
        mv.append(move.clone())
        spr.append(s['spr'][0, :, [0, 1, 3, 4]].clone())
    return {'move': torch.stack(mv, 1).cpu().numpy().astype(np.float32),
            'pdead': torch.stack(pdead, 1).cpu().numpy().astype(np.float32),
            'hazard': torch.stack(haz, 1).cpu().numpy().astype(np.float32),
            'spr': torch.stack(spr).cpu().numpy().astype(np.int16)}


def objects(ctx: dict, unk: dict | None) -> list[tuple]:
    """(kind, slot, type, dx, dy px relative to Mario, unknown) of every present object of the real state."""
    out = []
    for key, tcol, pcol in (('spr', 1, 3), ('ext', 0, 1), ('clu', 0, 1), ('bnc', 0, 1)):
        x = ctx[key][0].cpu().numpy()
        pres = x[:, 0] > 0
        for i in np.flatnonzero(pres):
            t = int(x[i, tcol])
            u = bool(unk is not None and key in unk and unk[key][min(max(t, 0), len(unk[key]) - 1)])
            out.append((key, SLOT_OFF[key] + int(i), t, int(x[i, pcol]), int(x[i, pcol + 1]), u))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--level', required=True)
    p.add_argument('--noop', type=int, default=0)
    p.add_argument('--out', required=True)
    p.add_argument('--attempt', type=int, default=1, help='shown in the video')
    p.add_argument('--own', default='', help='the agent\'s own recordings so far (comma-separated): what it met >= 300 '
                   'frames counts as known')
    p.add_argument('--unk-p', type=float, default=0.5)
    p.add_argument('--unk-tile', type=float, default=0.2)
    p.add_argument('--alts', type=int, default=3)
    p.add_argument('--plans', type=int, default=128)
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--novel-train', default='runs/smw/obj_misc/train')
    p.add_argument('--unk-luts', default='', help='rare tables from export_unk_luts.py instead of --novel-train / --own')
    a = p.parse_args()
    dev = 'cuda'
    pl = ObjPlanner(a.weights, dev, a.plans, 0, 32, 20.0, 5.0, seed=a.seed, n_mut=8, risk=1.0, gain_cap=27.0,
                    compile=True)
    model = pl.omodels[0]
    unk_np = None
    if a.unk_p > 0 or a.unk_tile > 0:
        if a.unk_luts:
            rare = {k: v.astype(bool) for k, v in np.load(a.unk_luts).items()}
        else:
            _, rare = novelty_rule(a.novel_train, own_dirs=tuple(x for x in a.own.split(',') if x), luts=True)
        pl.unk = {k: torch.from_numpy(v).to(dev) for k, v in rare.items()}
        pl.unk_p, pl.unk_tile = a.unk_p, a.unk_tile
        unk_np = {k: np.asarray(v) for k, v in rare.items()}
    tile_cls = model.tile_cls_of.cpu().numpy() if hasattr(model, 'tile_cls_of') else None
    key = secrets.token_bytes(16)
    lis = Listener(('127.0.0.1', 0), authkey=key)
    env = dict(os.environ, PYTHONPATH='scripts', OMP_NUM_THREADS='1')
    env.pop('HSA_OVERRIDE_GFX_VERSION', None)
    proc = subprocess.Popen(['.venv/bin/python', '-W', 'ignore', 'scripts/smw_wm_env_server.py', str(lis.address[1]),
                             key.hex(), str(Path(a.base) / 'results.json')], env=env)
    conn = lis.accept()
    conn.send({'level': a.level, 'noop': a.noop, 'part': 'test', 'max_steps': a.max_steps, 'objects': True,
               'wide': True})
    prev = torch.zeros(1, PLAN, dtype=torch.long, device=dev)
    ohist: deque = deque(maxlen=16)
    decs, t0 = [], time.time()
    while True:
        kind, *msg = conn.recv()
        if kind == 'init':
            continue
        if kind == 'end':
            summary = msg[0]
            break
        objs = msg[3]
        ctx = pl.batch([objs], [list(ohist)])
        ohist.append(objs)
        ctx = {**ctx, 'prev': prev[:, 0]}
        shifted = torch.cat([prev[:, 1:], prev[:, -1:]], 1)[:, None]
        const = torch.arange(N_ACT, device=dev)[None, :, None].expand(1, N_ACT, PLAN)
        cand = torch.cat([shifted, pl.mutate(shifted.expand(1, pl.n_mut, PLAN)), const,
                          pl.sticky(1, pl.n_plans - 1 - pl.n_mut - N_ACT)], 1)
        val, pd, gain = (x[0] for x in pl.value(ctx, cand))
        order = val.argsort(descending=True)
        b = int(order[0])
        alts = [int(i) for i in order[1:] if not torch.equal(cand[0, i], cand[0, b])][:a.alts]
        idx = [b] + alts
        im = imagine(pl, model, ctx, cand[0, idx])
        br = brain(model, ctx, int(cand[0, b, 0]))
        prev = cand[:, b]
        decs.append({'plan': cand[0, b].cpu().numpy().astype(np.uint8), 'button': int(cand[0, b, 0]),
                     'val': val.cpu().numpy().astype(np.float32), 'pd': pd.cpu().numpy().astype(np.float32),
                     'gain': gain.cpu().numpy().astype(np.float32), 'idx': idx,
                     'move': im['move'], 'pdead': im['pdead'], 'hazard': im['hazard'], 'spr': im['spr'],
                     'mario0': np.asarray(objs['mario'], np.float32),
                     'objects': objects(ctx, unk_np), 'tiles': ctx['tiles'][0].cpu().numpy().astype(np.int16),
                     **br})
        conn.send(cand[0, b].tolist())
        if len(decs) % 50 == 0:
            print(f'{a.level} decision {len(decs)}: {time.time() - t0:.0f} s, chosen P(dead) {float(pd[b]):.2f} '
                  f'ground {float(gain[b]):.1f}', flush=True)
    conn.send(None)
    proc.wait()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rare_tile = unk_np['tile'] if unk_np is not None and 'tile' in unk_np else None
    with open(out, 'wb') as fh:
        pickle.dump({'agent': 'model', 'weights': a.weights, 'level': a.level, 'noop': a.noop, 'attempt': a.attempt,
                     'max_steps': a.max_steps, 'summary': summary, 'decisions': decs, 'tile_cls': tile_cls,
                     'rare_tile': rare_tile, 'n_slot': N_SLOT}, fh)
    print(f"{a.level} noop {a.noop} attempt {a.attempt}: progress {summary['progress']:.2f} goal "
          f"{int(summary['goal'])} died {int(summary['died'])}, {len(decs)} decisions in {time.time() - t0:.0f} s "
          f"-> {out}", flush=True)


if __name__ == '__main__':
    main()
