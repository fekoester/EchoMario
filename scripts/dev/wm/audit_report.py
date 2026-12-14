#!/usr/bin/env python
"""Report of smw_wm_play.py --audit runs: for the plans the planner actually chose, predicted vs real P(dead) and ground
gained (tiles in 30 decisions), overall, by predicted gain, and in the decisions before real deaths.

    .venv/bin/python scripts/dev/wm/audit_report.py runs/smw/obj_f0/models/owm1.audit.play.json ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MAX_GAIN = 27.0  # tiles: the most ground any recorded 30-decision plan gained (full run, ~26.4)


def main() -> None:
    for f in sys.argv[1:]:
        rows = json.loads(Path(f).read_text())
        au = [(r['level'], r['noop'], i, len(r['audit']), *x) for r in rows for i, x in enumerate(r['audit'])]
        if not au:
            print(f, 'no audit rows')
            continue
        pd, pg, st, rg = (np.array([x[k] for x in au], float) for k in (4, 5, 6, 7))
        dead = st == 1
        print(f"\n{Path(f).name}: {len(rows)} episodes, prog {np.mean([r['progress'] for r in rows]):.3f}, died "
              f"{np.mean([r['died'] for r in rows]):.2f}; {len(au)} chosen plans audited")
        print(f"  chosen plans: predicted P(dead) {pd.mean():.3f} vs real {dead.mean():.3f}; predicted gain "
              f"{pg.mean():.1f} vs real {rg.mean():.1f} tiles (real, survivors {rg[~dead].mean():.1f}); "
              f"impossible predicted gain (> {MAX_GAIN:.0f}) in {np.mean(pg > MAX_GAIN):.1%}")
        print(f"  really deadly chosen plans: {dead.sum()} ({dead.mean():.1%}), of these predicted P(dead) < 0.2: "
              f"{np.mean(pd[dead] < 0.2):.1%}")
        print('  by predicted gain:   n    pred P(dead)  real dead   pred gain  real gain')
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 27), (27, 35), (35, 99)):
            m = (pg >= lo) & (pg < hi)
            if m.sum():
                print(f"    {lo:3d}-{hi:<3d} {m.sum():7d}      {pd[m].mean():.3f}      {dead[m].mean():.3f}"
                      f"      {pg[m].mean():5.1f}      {rg[m].mean():5.1f}")
        # the last 8 decisions of episodes that ended in a death
        late = np.array([x[3] - x[2] <= 8 for x in au]) & np.array(
            [any(r['died'] for r in rows if (r['level'], r['noop']) == (x[0], x[1])) for x in au])
        if late.any():
            print(f"  last 8 decisions before a real death: predicted P(dead) {pd[late].mean():.3f}, chosen plan really "
                  f"dies {dead[late].mean():.3f}, predicted gain {pg[late].mean():.1f} vs real {rg[late].mean():.1f}")


if __name__ == '__main__':
    main()
