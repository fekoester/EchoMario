#!/usr/bin/env python
"""Episodes for a player that runs in another process / venv (smw_wm_play.py: the world model on the GPU in
~/venvs/rocm; the emulator here in .venv). Connects to the player's multiprocessing Listener, then loops:

  receive a job (level, start delay, max steps) or None (stop)
  play it: at every decision (every 4 steps) send ('obs', packed frame) and receive a button, held for 4 steps
  at the end send ('end', summary)

The episode protocol is smw_transformer_eval.py's: through doors and pipes, stagnation after 300 steps without
progress. Frames are packed as in smw_wm_collect.py (cell bit patterns uint16, sprite speeds int8, scalars fp16).

    .venv/bin/python scripts/smw_wm_env_server.py <port> <authkey hex> <config json path>
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing.connection import Client  # noqa: E402

import numpy as np  # noqa: E402
from smw_wm_collect import pack  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

warnings.filterwarnings('ignore')
DECIDE = 4


def main() -> None:
    port, key, cfg_path = sys.argv[1:4]
    cfg = json.loads(open(cfg_path).read())['config']
    conn = Client(('127.0.0.1', int(port)), authkey=bytes.fromhex(key))
    while True:
        job = conn.recv()
        if job is None:
            break
        t0 = time.perf_counter()
        env = SMWEnv(job['level'], max_steps=job['max_steps'], **grid_kwargs(cfg))
        env.through_exits = True
        obs, info = env.reset()
        env.set_render(False)
        for _ in range(job['noop']):
            obs, *_ = env.step(0)
        env.track.steps = env.track.since_progress = 0
        done, steps = False, 0
        while not done:
            conn.send(('obs', pack(np.asarray(obs, np.float32))))
            a = int(conn.recv())
            for _ in range(DECIDE):
                obs, _r, te, tr, info = env.step(a)
                steps += 1
                if te or tr:
                    done = True
                    break
        env.close()
        conn.send(('end', {**{k: job[k] for k in ('level', 'noop', 'part')}, 'progress': float(info['progress']),
                           'goal': bool(info['reached_goal']), 'died': bool(info['died']), 'rooms': int(info['room']),
                           'steps': steps, 'seconds': round(time.perf_counter() - t0, 1)}))


if __name__ == '__main__':
    main()
