#!/usr/bin/env python
"""Which SMW sprites work on their own? (2026-12-11) The killer spots of the held-out levels are sprites the 48 training
levels never contain. To show the world model the game's whole sprite catalogue (domain randomisation, without
looking at which sprites the held-out levels use), every sprite number 0x00-0xC8 is spawned the way the level mutation
spawns enemies (smw_env._fire_spawns: number, status 1 = init, position) on flat ground ~5 tiles ahead of Mario in a
plain training level, Mario standing still, and watched for 2 s (120 frames):
  alive    frames the slot stays occupied by that number (status != 0)
  moved    how far it moved (px)
  hurt     Mario got hurt / died (it reached him or shot at him)
  frozen   the game's frame counter stopped (crash / softlock)
A sprite is usable if it stays >= 60 frames, keeps its number, and the game runs. Output: json list + table.

    PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/sprite_probe.py --level YoshiIsland2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from death_real import CFG

from echomario.envs.smw_env import SMWEnv, grid_kwargs


def probe(env: SMWEnv, state, num: int, dx: int, frames: int) -> dict:
    env.set_sim_state(state)
    w = env._wram()
    m = env.mario(w)
    mem = env.retro.unwrapped.data.memory
    i = 9
    x, y = m['x'] + dx, m['y'] + 8  # Mario's y is his top: + 8 keeps a 16 px sprite on his ground
    for a, v in ((0x9E, num), (0x14C8, 1), (0xE4, x & 0xFF), (0x14E0, x >> 8), (0xD8, y & 0xFF), (0x14D4, y >> 8),
                 (0x161A, 0xFF)):
        mem.assign(0x7E0000 + a + i, '|u1', v)
    alive, xs, hurt, f0, frozen = 0, [], False, int(w[0x14]), False
    power0 = m['power']
    for f in range(frames):
        env.emulate(0)
        w = env._wram()
        if int(w[0x14C8 + i]) != 0 and int(w[0x9E + i]) == num:
            alive += 1
            xs.append(int(w[0xE4 + i]) | (int(w[0x14E0 + i]) << 8))
        mm = env.mario(w)
        if mm['anim'] == 9 or mm['power'] < power0 or int(w[0x1497]) > 0:
            hurt = True
        if f == frames - 1 and int(w[0x14]) == f0:
            frozen = True
    return {'num': num, 'alive': alive, 'moved': int(np.ptp(xs)) if xs else 0, 'hurt': hurt, 'frozen': frozen}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--level', default='YoshiIsland2')
    p.add_argument('--frames', type=int, default=120)
    p.add_argument('--out', default='runs/smw/sprite_probe.json')
    a = p.parse_args()
    cfg = json.loads(open(CFG).read())['config']
    env = SMWEnv(a.level, max_steps=10 ** 6, **grid_kwargs(cfg))
    env.reset()
    env.set_render(False)
    for _ in range(60):  # let the level settle
        env.emulate(0)
    state = env.get_sim_state()
    rows = []
    for num in range(0xC9):
        r = {k: v for k, v in probe(env, state, num, 80, a.frames).items()}
        r2 = probe(env, state, num, -80, a.frames)  # also behind Mario (some sprites only act on one side)
        r['alive'] = max(r['alive'], r2['alive'])
        r['moved'] = max(r['moved'], r2['moved'])
        r['hurt'] = r['hurt'] or r2['hurt']
        r['frozen'] = r['frozen'] or r2['frozen']
        r['usable'] = bool(r['alive'] >= a.frames // 2 and not r['frozen'])
        rows.append(r)
    env.close()
    Path(a.out).write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if r['usable']]
    print(f'{len(ok)} of {len(rows)} sprite numbers usable on their own in {a.level}; '
          f'{sum(r["moved"] > 8 for r in ok)} move, {sum(r["hurt"] for r in ok)} hurt Mario')
    for r in rows:
        print(f"  0x{r['num']:02X} alive {r['alive']:3d} moved {r['moved']:4d} {'hurt' if r['hurt'] else '    '} "
              f"{'FROZEN' if r['frozen'] else ''} {'usable' if r['usable'] else ''}")


if __name__ == '__main__':
    main()
