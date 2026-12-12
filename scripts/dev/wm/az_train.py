#!/usr/bin/env python
"""Trainer of the AlphaZero-style teacher's proposal network (2026-12-12; az_net.py, data from oracle3.py). Runs
next to self-play on the GPU: whenever enough new self-play segments exist, it trains the network further on all
self-play decisions so far and writes the next version (runs/smw/az/policy/v<n>.pt), which the self-play workers
pick up at their next segment.

Target per decision (the search result): for each first button b the best real value v_b among the candidates
starting with b (every button has one: the held-button plans), soft target p_b ~ exp((v_b - max v) / tau).
Each version is trained from scratch (continuing from the previous version overfitted: training-level CE fell
2.17 -> 1.41 over v1-v3 while held-out CE rose 2.67 -> 3.63) with early stopping on a validation split of the
training levels (every 6th training level by name hash; its self-play is never trained on). Reported, never used for
any choice: the held-out levels' eval segments (cross-entropy and how often the network's top button is the button
the search chose).

    env -u HSA_OVERRIDE_GFX_VERSION PYTHONPATH=scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/az_train.py
"""
from __future__ import annotations

import argparse
import copy
import json
import zlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from az_net import N_BTN, OBS_KEYS, PolicyNet, feats


def load_file(path: Path, tau: float):
    z = np.load(path)
    n = len(z['chosen'])
    off = np.r_[0, np.cumsum(z['n_cand'])]
    first, val = z['c_first'].astype(np.int64), z['c_val'].astype(np.float32)
    vb = np.full((n, N_BTN), -np.inf, np.float32)
    for i in range(n):
        np.maximum.at(vb[i], first[off[i]:off[i + 1]], val[off[i]:off[i + 1]])
    tgt = np.exp((vb - vb.max(1, keepdims=True)) / tau)
    tgt /= tgt.sum(1, keepdims=True)
    chosen_btn = first[off[:-1] + z['chosen'].astype(np.int64)]
    f = feats({k: z[k] for k in OBS_KEYS}, z['prev'], z['stalled'], z['since'])
    return f, torch.as_tensor(tgt), torch.as_tensor(chosen_btn), json.loads(str(z['meta']))['level']


def cat(parts):
    return ({k: torch.cat([p[0][k] for p in parts]) for k in parts[0][0]}, torch.cat([p[1] for p in parts]),
            torch.cat([p[2] for p in parts]))


def to(f, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in f.items()}


@torch.no_grad()
def evaluate(net, data, dev, bs=4096):
    f, tgt, ch = data
    ce = agree = 0.0
    n = len(tgt)
    for i in range(0, n, bs):
        lg = net(to({k: v[i:i + bs] for k, v in f.items()}, dev))
        t = tgt[i:i + bs].to(dev)
        ce += float(-(t * F.log_softmax(lg, -1)).sum())
        agree += float((lg.argmax(-1).cpu() == ch[i:i + bs]).sum())
    return ce / max(1, n), agree / max(1, n)


def is_val_level(level: str) -> bool:
    return zlib.crc32(level.encode()) % 6 == 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='runs/smw/az')
    p.add_argument('--tau', type=float, default=1.0, help='softness of the target (tiles of value)')
    p.add_argument('--first', type=int, default=60, help='training segments before the first version')
    p.add_argument('--new-frac', type=float, default=0.3, help='next version after this many new segments (fraction '
                   'of all, at least --min-new)')
    p.add_argument('--min-new', type=int, default=45)
    p.add_argument('--max-steps', type=int, default=4000)
    p.add_argument('--eval-every', type=int, default=25)
    p.add_argument('--patience', type=int, default=8, help='evaluations without a better validation CE')
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=1e-2)
    p.add_argument('--hours', type=float, default=9.5)
    p.add_argument('--split', default='level', help='validation split: level (every 6th training level: does it '
                   'transfer to new levels) or segment (every 6th segment: does it know the level from another spot; '
                   'for a teacher that may memorize its levels)')
    a = p.parse_args()
    root = Path(a.root)
    (root / 'policy').mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log = open(root / 'train.log', 'a')

    def say(s):
        line = time.strftime('%a %H:%M:%S ') + s
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()

    versions = sorted(int(f.stem[1:]) for f in (root / 'policy').glob('v*.pt'))
    v = versions[-1] if versions else 0
    loaded, parts, vloaded, tparts, pnames = set(), [], set(), [], []
    n_at_last = None
    end = time.time() + 3600 * a.hours
    say(f'trainer start on {dev}: version {v}; from scratch per version, early stopping on the validation '
        f'{"levels" if a.split == "level" else "segments"}')
    hist_path = root / 'train_history.json'
    hist = json.loads(hist_path.read_text()) if hist_path.exists() else []
    while time.time() < end and not (root / 'STOP').exists():
        files = sorted(f for f in (root / 'train').glob('*.npz') if not f.name.endswith('.tmp.npz')) \
            if (root / 'train').exists() else []
        if n_at_last is None:
            n_at_last = len(files) if v else 0
        need = a.first if v == 0 else max(a.min_new, int(a.new_frac * n_at_last))
        if len(files) - (n_at_last if v else 0) < need:
            time.sleep(30)
            continue
        t0 = time.time()
        for f in files:
            if f.name not in loaded:
                parts.append(load_file(f, a.tau))
                pnames.append(f.name)
                loaded.add(f.name)
        for f in sorted((root / 'eval').glob('v*/*.npz')) if (root / 'eval').exists() else []:
            if str(f) not in vloaded and not f.name.endswith('.tmp.npz'):
                tparts.append(load_file(f, a.tau))
                vloaded.add(str(f))
        isval = [is_val_level(q[3]) if a.split == 'level' else zlib.crc32(name.encode()) % 6 == 0
                 for q, name in zip(parts, pnames)]
        trp = [q for q, iv in zip(parts, isval) if not iv]
        vap = [q for q, iv in zip(parts, isval) if iv]
        tr, va = cat(trp), cat(vap)
        n = len(tr[1])
        g = to(tr[0], dev)
        tgt = tr[1].to(dev)
        torch.manual_seed(v)
        net = PolicyNet().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
        best, best_state, best_step, bad, step = float('inf'), None, 0, 0, 0
        while step < a.max_steps and bad < a.patience:
            net.train()
            for _ in range(a.eval_every):
                idx = torch.randint(0, n, (a.batch,), device=dev)
                lg = net({k: x[idx] for k, x in g.items()})
                loss = -(tgt[idx] * F.log_softmax(lg, -1)).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            step += a.eval_every
            net.eval()
            vce, _ = evaluate(net, va, dev)
            if vce < best - 1e-4:
                best, best_state, best_step, bad = vce, copy.deepcopy(net.state_dict()), step, 0
            else:
                bad += 1
        net.load_state_dict(best_state)
        net.eval()
        tr_ce, tr_agree = evaluate(net, tr, dev)
        va_ce, va_agree = evaluate(net, va, dev)
        te_ce, te_agree = evaluate(net, cat(tparts), dev) if tparts else (float('nan'), float('nan'))
        v += 1
        tmp = root / 'policy' / f'v{v}.tmp'
        torch.save({k: t.detach().cpu() for k, t in net.state_dict().items()}, tmp)
        tmp.rename(root / 'policy' / f'v{v}.pt')
        n_at_last = len(files)
        ent = float(-(tr[1] * torch.log(tr[1].clamp_min(1e-12))).sum(-1).mean())
        hist.append({'version': v, 'segments': len(files), 'decisions': n, 'steps': best_step, 'train_ce': tr_ce,
                     'train_agree': tr_agree, 'valsplit_ce': va_ce, 'valsplit_agree': va_agree,
                     'valsplit_decisions': len(va[1]), 'val_ce': te_ce, 'val_agree': te_agree,
                     'val_decisions': sum(len(q[1]) for q in tparts), 'target_entropy': ent,
                     'seconds': round(time.time() - t0)})
        hist_path.write_text(json.dumps(hist, indent=1))
        say(f'v{v}: {len(files)} segments, {n} training decisions, best at step {best_step} | train CE {tr_ce:.3f} '
            f'agree {tr_agree:.2f} | validation {a.split}s CE {va_ce:.3f} agree {va_agree:.2f} ({len(va[1])} dec) | '
            f'held-out CE {te_ce:.3f} agree {te_agree:.2f} | {time.time() - t0:.0f} s')
        del g, tgt
    say('TRAINER DONE')


if __name__ == '__main__':
    main()
