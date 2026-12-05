#!/usr/bin/env python
"""One SMW environment as a separate process, for a learner running in another venv (smw_ppo_finetune.py: torch on
the GPU there, the emulator here). Connects to the learner's multiprocessing Listener and serves decisions: each
received action is held for 4 steps; it answers (observation (fp16), reward * scale, episode over, episode summary).
A new episode (random training level, random start delay 0..40, through doors / pipes) starts automatically.

    .venv/bin/python scripts/smw_env_server.py <port> <authkey hex> <config json path> <levels comma list> <seed> <max steps>
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from multiprocessing.connection import Client  # noqa: E402

import numpy as np  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

warnings.filterwarnings('ignore')
DECIDE = 4
REWARD_SCALE = 0.1
OBS = 22 * 28 * 15 + 19


def main() -> None:
    port, key, cfg_path, levels, seed, max_steps = sys.argv[1:7]
    cfg = json.loads(open(cfg_path).read())['config']
    levels = levels.split(',')
    rng = np.random.default_rng(int(seed))
    conn = Client(('127.0.0.1', int(port)), authkey=bytes.fromhex(key))
    env = None

    def new_episode():
        nonlocal env
        level = levels[int(rng.integers(len(levels)))]
        if env is None:
            env = SMWEnv(level, max_steps=int(max_steps), **grid_kwargs(cfg))
            env.through_exits = True
        obs, _ = env.reset(options={'level': level})  # one emulator per process: reset loads the level's state
        env.set_render(False)
        for _ in range(int(rng.integers(0, 41))):
            obs, *_ = env.step(0)
        env.track.steps = env.track.since_progress = 0
        assert obs.shape[0] == OBS, obs.shape
        return obs.astype(np.float16), level

    obs, level = new_episode()
    conn.send(obs)
    while True:
        a = conn.recv()
        if a is None:
            break
        rew, done, end = 0.0, False, None
        for _ in range(DECIDE):
            o, r, te, tr, info = env.step(int(a))
            rew += r
            if te or tr:
                done = True
                end = {'level': level, 'progress': float(info['progress']), 'died': bool(info['died']),
                       'goal': bool(info['reached_goal']), 'steps': int(env.track.steps), 'timeout': bool(tr)}
                break
        if done:
            obs, level = new_episode()
        else:
            obs = o.astype(np.float16)
        conn.send((obs, rew * REWARD_SCALE, done, end))
    env.close()


if __name__ == '__main__':
    main()
