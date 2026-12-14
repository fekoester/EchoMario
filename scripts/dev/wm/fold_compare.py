#!/usr/bin/env python
"""Recipes over all folds (2026-12-11; play on 64 held-out levels instead of fold 0's 16). A = ospF's recipe,
B = A + 1 epoch rollout fine-tuning (ospFR), C = A + --hist 8 (ospFh_f<k>), D = A + up/down plans (ospFu_f<k>).
Per fold: mean progress / goals / deaths of each recipe's runs; overall per recipe vs A: per-level means (episodes of
both starts and all runs), the paired difference X - A over the levels both have with its standard error, and how
many levels each wins.

    python3 scripts/dev/wm/fold_compare.py [--recipes A,B,C,D] [--ref A]   (T, U: chain_ft.sh fine-tune protocol)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

M = Path('runs/smw/obj_f0/models')
RUNS = {0: {'A': ('ospF', ['spF_w', 'spF_w2', 'spF_d1', 'spF_d2']), 'B': ('ospFR', ['spFR_d1', 'spFR_d2', 'spFR_d3', 'spFR_d4'])}}
RUNS[0]['R'] = ('resF', ['pR_f0_1', 'pR_f0_2'])  # 2026-12-13: reservoir imaginator (res_train.py, res_play.sh)
for k in (1, 2, 3):
    RUNS[k] = {'A': (f'ospF_f{k}', [f'pA_f{k}_1', f'pA_f{k}_2']), 'B': (f'ospFR_f{k}', [f'pB_f{k}_1', f'pB_f{k}_2'])}
for k in (0, 1, 2, 3):
    RUNS[k]['C'] = (f'ospFh_f{k}', [f'pC_f{k}_1', f'pC_f{k}_2'])
    RUNS[k]['D'] = (f'ospFu_f{k}', [f'pD_f{k}_1', f'pD_f{k}_2'])
    RUNS[k]['T'] = (f'ospFT_f{k}', [f'pT_f{k}_1', f'pT_f{k}_2'])  # fine-tune protocol (chain_ft.sh): control
    RUNS[k]['U'] = (f'ospFTu_f{k}', [f'pU_f{k}_1', f'pU_f{k}_2'])  # fine-tune protocol: D's data
    RUNS[k]['L'] = (f'ospFL_f{k}', [f'pL_f{k}_1', f'pL_f{k}_2'])  # chain_ceiling.sh: T + the held-out recordings


def main() -> None:
    import sys
    rec = sys.argv[sys.argv.index('--recipes') + 1].split(',') if '--recipes' in sys.argv else ['A', 'B', 'C', 'D']
    ref = sys.argv[sys.argv.index('--ref') + 1] if '--ref' in sys.argv else 'A'
    rec = [ref] + [r for r in rec if r != ref]
    per_level = {r: defaultdict(list) for r in rec}
    print(f'{"fold":5s} {"recipe":6s} {"runs":>4s} {"progress":>9s} {"goals":>6s} {"died":>5s}')
    for k in RUNS:
        o = Path('runs/smw/wm_f0') / ('oracle_p24.json' if k == 0 else f'oracle_p24_f{k}.json')
        if o.exists():  # the same planner with the real game as its model (oracle_mpc.py): the target
            d = [x for x in json.loads(o.read_text()) if x['part'] == 'test']
            print(f'{k:5d} {"oracle":6s} {1:4d} {np.mean([x["progress"] for x in d]):9.3f} '
                  f'{np.mean([x["goal"] for x in d]):6.1%} {np.mean([x["died"] for x in d]):5.0%}')
        for r, (model, tags) in RUNS[k].items():
            if r not in rec:
                continue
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
    print()
    for r in rec[1:]:
        common = sorted(set(per_level[ref]) & set(per_level[r]))
        if len(common) < 2:
            continue
        a = np.array([np.mean(per_level[ref][lv]) for lv in common])
        b = np.array([np.mean(per_level[r][lv]) for lv in common])
        d = b - a
        print(f'{r} vs {ref} on {len(common)} levels: {ref} {a.mean():.3f}, {r} {b.mean():.3f}, {r} - {ref} {d.mean():+.3f} '
              f'(se {d.std(ddof=1) / np.sqrt(len(d)):.3f}); {r} better on {int((d > 0.02).sum())}, worse on '
              f'{int((d < -0.02).sum())}, equal on {int((abs(d) <= 0.02).sum())}')

if __name__ == '__main__':
    main()
