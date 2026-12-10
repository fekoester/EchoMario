#!/usr/bin/env python
"""Does the model get Mario's contacts with sprites right in ONE step? (2026-12-10) drift_breakdown.py: plans with a
sprite near Mario make 60% of the worst imagination misses. Here every held-out transition (one decision = 8 frames)
is tagged by what really happened between the two recorded frames, and the one-step errors are compared per tag:
  stomp      a sprite that was within 48 px of Mario became smushed / killed / stunned (status 2, 3, 4, 9 from 8) and
             Mario was not hit
  hit        Mario got hurt (invulnerability started or power-up got smaller), not dead
  death      the decision ended in death (status target 1)
  kick_carry Mario started / stopped carrying, or a near sprite became kicked (10) / carried (11)
  near       a sprite within 48 px, none of the above
  clear      no sprite within 48 px
Per tag: share, Mario move error (x / y px), Mario y-speed error, P(dead) mean vs real, the near sprites' move error
and their next-status accuracy; for stomp / kick: did the model predict the event sprite's new status, and Mario's
upward bounce (vy < 0 after a stomp)?

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/interaction_audit.py \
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

NEAR = 48


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights', nargs='+')
    p.add_argument('--data', default='runs/smw/obj_misc/test')
    p.add_argument('--files', type=int, default=30)
    p.add_argument('--n', type=int, default=400000, help='transitions evaluated')
    p.add_argument('--misc', action='store_true', help='data with the extra RAM fields (models with --frame-input)')
    a = p.parse_args()
    files = sorted(f for f in Path(a.data).glob('*.npz') if f.stat().st_size)
    files = sorted(np.random.default_rng(0).choice(files, min(a.files, len(files)), replace=False).tolist())
    g = load(files, 'cuda', 8, False, a.misc, False)
    n = len(g['tr']['cur'])
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:a.n].cuda()
    print(f'{len(files)} files, {n} transitions, {len(idx)} evaluated')
    for wpath in a.weights:
        m = load_model(wpath)
        rec = {k: [] for k in ('tag', 'ex', 'ey', 'evy', 'pdead', 'dead', 'sp_err', 'sp_n', 'sp_stat_ok',
                               'ev_stat_ok', 'ev_n', 'bounce_real', 'bounce_pred')}
        for c in range(0, len(idx), 2048):
            i = idx[c:c + 2048]
            t = {k: v[i] for k, v in g['tr'].items()}
            s = state(g, t['cur'], t['root'], t['sub0'], t['move'], t['prev'])
            with torch.autocast('cuda', dtype=torch.float16):
                o = m(s, t['act'].long())
            o = {k: v.float() for k, v in o.items() if k != 'overflow'}
            e = (o['mmove'] - t['mmove'].float()).abs() * 16
            nm = g['mario'][t['nxt']].float()
            cm = s['mario']
            cs, ns = s['spr'], g['spr'][t['nxt']].long()
            near = (cs[..., 0] > 0) & (cs[..., 3].abs() < NEAR) & (cs[..., 4].abs() < NEAR)
            dead = t['st'] == 1
            hit = ((nm[:, 17] > 0.5) & (cm[:, 17] < 0.5)) | (nm[:, 4:8].argmax(1) < cm[:, 4:8].argmax(1))
            hit &= ~dead
            st0, st1 = cs[..., 2], ns[..., 2]
            same = ns[..., 0] > 0
            stomp_s = near & same & (st0 == 8) & torch.isin(st1, torch.tensor([2, 3, 4, 9], device='cuda'))
            kick_s = near & same & torch.isin(st1, torch.tensor([10, 11], device='cuda')) & (st1 != st0)
            carry = (nm[:, 14] > 0.5) != (cm[:, 14] > 0.5)
            stomp = stomp_s.any(1) & ~hit & ~dead
            kick = (kick_s.any(1) | carry) & ~hit & ~dead & ~stomp
            tag = torch.full((len(i),), 5, device='cuda')  # clear
            tag[near.any(1)] = 4
            tag[kick] = 3
            tag[stomp] = 0
            tag[hit] = 1
            tag[dead] = 2
            rec['tag'].append(tag)
            rec['ex'].append(e[:, 0])
            rec['ey'].append(e[:, 1])
            rec['evy'].append((o['mario'][:, 1] - nm[:, 1]).abs() * 64)
            rec['pdead'].append(o['status'].softmax(-1)[:, 1])
            rec['dead'].append(dead.float())
            both = near & same
            se = ((o['spr_dpos'] * 16 - (ns[..., 3:5] - cs[..., 3:5]).float()).abs().sum(-1)) * both
            rec['sp_err'].append(se.sum(1))
            rec['sp_n'].append(both.sum(1))
            ok = (o['spr_status'].argmax(-1) == st1.clamp(0, 15)) & both
            rec['sp_stat_ok'].append(ok.sum(1))
            ev = stomp_s | kick_s
            rec['ev_stat_ok'].append((ok & ev).sum(1))
            rec['ev_n'].append(ev.sum(1))
            rec['bounce_real'].append((nm[:, 1] < 0) & stomp)
            rec['bounce_pred'].append((o['mario'][:, 1] < 0) & stomp)
        r = {k: torch.cat(v).float().cpu().numpy() for k, v in rec.items()}
        names = ('stomp', 'hit', 'death', 'kick_carry', 'near', 'clear')
        print(f'\n{Path(wpath).stem}: one-step errors per situation (Mario move x / y px, y-speed px/frame; sprites '
              f'within {NEAR} px)')
        print(f'  {"tag":11s} {"share":>7s} {"Mario x":>8s} {"Mario y":>8s} {"vy":>6s} {"P(dead)":>8s} {"dead":>6s} '
              f'{"spr err":>8s} {"spr stat":>9s} {"event stat":>11s} {"bounce real/pred":>17s}')
        for j, name in enumerate(names):
            x = r['tag'] == j
            if not x.any():
                continue
            spn = r['sp_n'][x].sum()
            evn = r['ev_n'][x].sum()
            bnc = (f"{r['bounce_real'][x].mean():.0%} / {r['bounce_pred'][x].mean():.0%}" if name == 'stomp' else '')
            print(f'  {name:11s} {x.mean():7.2%} {r["ex"][x].mean():8.2f} {r["ey"][x].mean():8.2f} '
                  f'{r["evy"][x].mean():6.2f} {r["pdead"][x].mean():8.3f} {r["dead"][x].mean():6.3f} '
                  f'{r["sp_err"][x].sum() / max(spn, 1):8.2f} {r["sp_stat_ok"][x].sum() / max(spn, 1):9.1%} '
                  f'{(r["ev_stat_ok"][x].sum() / evn if evn else float("nan")):11.1%} {bnc:>17s}')
        tot = r['ex'] + r['ey']
        print('  share of the summed Mario one-step error: ' + ', '.join(
            f'{nm_} {tot[r["tag"] == j].sum() / tot.sum():.0%}' for j, nm_ in enumerate(names)))


if __name__ == '__main__':
    main()
