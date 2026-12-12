#!/usr/bin/env python
"""AlphaZero-style teacher, per network version (2026-12-12): the held-out eval segments (the same 32 starts for
every version; v0 = no network = oracle2's search) - new ground (tiles), deaths, goals, how often a network proposal
won the search - paired against v0; and the trainer's history (held-out cross-entropy / agreement with the search).

    python3 scripts/dev/wm/az_report.py [runs/smw/az]
"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/smw/az')
ev = {}
for d in sorted((root / 'eval').glob('v*'), key=lambda d: int(d.name[1:])):
    rows = {}
    for f in d.glob('*.npz'):
        if f.name.endswith('.tmp.npz'):
            continue
        m = json.loads(str(np.load(f)['meta']))
        rows[m['id']] = m
    ev[int(d.name[1:])] = rows
print('version  segs   gain/seg  died  goal  policy wins/dec  sec/dec  | vs v0 (paired gain)')
base = ev.get(0, {})
for v, rows in ev.items():
    if not rows:
        continue
    g = np.array([r['gain'] for r in rows.values()])
    dec = sum(r['decisions_played'] for r in rows.values())
    pw = sum(r['policy_wins'] for r in rows.values()) / max(1, dec)
    sec = sum(r['seconds'] for r in rows.values()) / max(1, dec)
    common = sorted(set(rows) & set(base))
    pair = ''
    if v and len(common) >= 4:
        d = np.array([rows[i]['gain'] - base[i]['gain'] for i in common])
        pair = f'{d.mean():+6.2f} (se {d.std(ddof=1) / np.sqrt(len(d)):.2f}, n {len(d)}, better {int((d > 0.5).sum())} ' \
               f'worse {int((d < -0.5).sum())})'
    print(f'v{v:<6d} {len(rows):4d}   {g.mean():7.2f}  {np.mean([r["died"] for r in rows.values()]):.2f}  '
          f'{np.mean([r["goal"] for r in rows.values()]):.2f}  {pw:15.2f}  {sec:7.2f}  | {pair}')
hp = root / 'train_history.json'
if hp.exists():
    print('\ntrainer: version, segments, decisions, train CE / agree, held-out CE / agree, target entropy')
    for h in json.loads(hp.read_text()):
        print(f"  v{h['version']:<3d} {h['segments']:5d} {h['decisions']:7d}  {h['train_ce']:.3f} / {h['train_agree']:.2f}"
              f"  {h['val_ce']:.3f} / {h['val_agree']:.2f}  {h['target_entropy']:.2f}")
tr = list((root / 'train').glob('*.npz')) if (root / 'train').exists() else []
print(f'\n{len(tr)} training segments, {sum(f.stat().st_size for f in tr) / 1e6:.1f} MB')
