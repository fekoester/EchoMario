#!/usr/bin/env python
"""Recipe A vs B over all folds (2026-12-11; play on 64 held-out levels instead of fold 0's 16). A = ospF's recipe,
B = A + 1 epoch rollout fine-tuning (ospFR). Per fold: mean progress / goals / deaths of each recipe's runs; overall:
per-level means (episodes of both starts and all runs), the paired difference B - A over the 64 levels with its
standard error, and how many levels each recipe wins.

    python3 scripts/dev/wm/fold_compare.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

M = Path('runs/smw/obj_f0/models')
RUNS = {0: {'A': ('ospF', ['spF_w', 'spF_w2', 'spF_d1', 'spF_d2']), 'B': ('ospFR', ['spFR_d1', 'spFR_d2', 'spFR_d3', 'spFR_d4'])}}
for k in (1, 2, 3):
    RUNS[k] = {'A': (f'ospF_f{k}', [f'pA_f{k}_1', f'pA_f{k}_2']), 'B': (f'ospFR_f{k}', [f'pB_f{k}_1', f'pB_f{k}_2'])}


def main() -> None:
    per_level = {'A': defaultdict(list), 'B': defaultdict(list)}
    print(f'{"fold":5s} {"recipe":6s} {"runs":>4s} {"progress":>9s} {"goals":>6s} {"died":>5s}')
    for k, rec in RUNS.items():
        for r, (model, tags) in rec.items():
            eps = []
            for t in tags:
                f = M / f'{model}.{t}.play.json'
                if f.exists():
                    eps.append(json.loads(f.read_text()))
            if not eps:
                print(f'{k:5d} {r:6s} {"-":>4s}')
                continue
            d = [x for e in eps for x in e]
            for x in d:
                per_level[r][x['level']].append(x['progress'])
            print(f'{k:5d} {r:6s} {len(eps):4d} {np.mean([x["progress"] for x in d]):9.3f} '
                  f'{np.mean([x["goal"] for x in d]):6.1%} {np.mean([x["died"] for x in d]):5.0%}')
    common = sorted(set(per_level['A']) & set(per_level['B']))
    if not common:
        return
    a = np.array([np.mean(per_level['A'][lv]) for lv in common])
    b = np.array([np.mean(per_level['B'][lv]) for lv in common])
    d = b - a
    print(f'\n{len(common)} held-out levels with both recipes: A {a.mean():.3f}, B {b.mean():.3f}, B - A {d.mean():+.3f} '
          f'(se {d.std(ddof=1) / np.sqrt(len(d)):.3f}); B better on {int((d > 0.02).sum())}, worse on '
          f'{int((d < -0.02).sum())}, equal on {int((abs(d) <= 0.02).sum())}')


if __name__ == '__main__':
    main()
