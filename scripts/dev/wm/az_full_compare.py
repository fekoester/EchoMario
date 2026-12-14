#!/usr/bin/env python
"""Full-level comparison of the AlphaZero-style teacher (oracle3.py --full) with the other teachers, paired per
(level, start) on the episodes both have (2026-12-13):
  - oracle2 (runs/smw/wm_f0/oracle2_all.json: 20 levels x starts 0 / 20, same rules: 7200 steps, stagnation 900);
  - the old oracle (oracle_p24*.json: all 64 levels x starts 0 / 20; 3600 steps, env stagnation 300, 10 buttons);
  - the A* teacher (astar_rescored.json: start 0 on all 64 levels, replayed in the current env; most runs stop at
    the first door).
Progress = room 0's x progress (1.0 only with the goal), as everywhere.

    python3 scripts/dev/wm/az_full_compare.py runs/smw/az_all/full_v3.json [--per-level]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

W = Path('runs/smw/wm_f0')


def load_rows(path) -> dict:
    return {(r['level'], int(r['noop'])): r for r in json.loads(Path(path).read_text())}


def main() -> None:
    args = [x for x in sys.argv[1:] if not x.startswith('--')]
    per_level = '--per-level' in sys.argv
    path = args[0] if args else 'runs/smw/az_all/full_v3.json'
    az = load_rows(path)
    old = {}
    for f in sorted(W.glob('oracle_p24.json')) + sorted(W.glob('oracle_p24_f[123].json')):
        old.update(load_rows(f))
    others = {'oracle2': load_rows(W / 'oracle2_all.json'), 'old oracle': old,
              'A*': {(r['level'], int(r['noop'])): r for r in json.loads((W / 'astar_rescored.json').read_text())
                     if int(r['noop']) == 0}}
    print(f'{Path(path).stem}: {len(az)} episodes, progress {np.mean([r["progress"] for r in az.values()]):.3f} '
          f'goal {np.mean([r["goal"] for r in az.values()]):.2f} died {np.mean([r["died"] for r in az.values()]):.2f}')
    print(f'\n{"vs":11s} {"pairs":>5s} {"levels":>6s} | {"AZ prog":>7s} {"other":>6s} {"diff":>6s} {"se":>5s} | '
          f'{"better":>6s} {"worse":>5s} | {"AZ goal":>7s} {"other":>5s} | {"AZ died":>7s} {"other":>5s}')
    for name, o in others.items():
        keys = sorted(set(az) & set(o))
        if not keys:
            print(f'{name:11s} no common episodes yet')
            continue
        a = np.array([az[k]['progress'] for k in keys])
        b = np.array([o[k]['progress'] for k in keys])
        d = a - b
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
        print(f'{name:11s} {len(keys):5d} {len({k[0] for k in keys}):6d} | {a.mean():7.3f} {b.mean():6.3f} '
              f'{d.mean():+6.3f} {se:5.3f} | {int((d > 0.005).sum()):6d} {int((d < -0.005).sum()):5d} | '
              f'{np.mean([az[k]["goal"] for k in keys]):7.2f} {np.mean([o[k]["goal"] for k in keys]):5.2f} | '
              f'{np.mean([az[k]["died"] for k in keys]):7.2f} {np.mean([o[k]["died"] for k in keys]):5.2f}')
    if per_level:
        print(f'\n{"level":18s} {"start":>5s} | {"AZ":>5s} {"oracle2":>7s} {"old":>5s} {"A*":>5s} | AZ end')
        for k in sorted(az):
            r = az[k]
            cell = [f'{others[n][k]["progress"]:.2f}' if k in others[n] else '-' for n in others]
            end = 'goal' if r['goal'] else 'died' if r['died'] else 'stagnated' if r['stagnated'] else 'time'
            print(f'{k[0]:18s} {k[1]:5d} | {r["progress"]:5.2f} {cell[0]:>7s} {cell[1]:>5s} {cell[2]:>5s} | {end}'
                  f'{" rooms " + str(r["rooms"]) if r["rooms"] else ""}')


if __name__ == '__main__':
    main()
