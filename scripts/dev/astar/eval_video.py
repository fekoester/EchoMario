"""Render a recorded astar_eval run (actions + scores) as an mp4: game screen (2x) and a panel with the
teacher's score for every button at each decision (chosen button highlighted).
   PYTHONPATH=scripts .venv/bin/python scripts/dev/astar/eval_video.py runs/smw/astar_eval/K_capped.json DonutPlains1 out.mp4 [rep]"""
import json
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from smw_imitation import grid_kwargs

from echomario.envs.smw_env import SMWEnv

NAMES = ['idle', 'right', 'run', 'jump', 'R+jump', 'run+jump', 'left', 'L+jump', 'up', 'down']
cfg = json.load(open('runs/smw/v3_all/results.json'))['config']
src, level, out = sys.argv[1:4]
rep = int(sys.argv[4]) if len(sys.argv) > 4 else 0
r = next(r for r in json.load(open(src))['rows'] if r['level'] == level and r.get('rep', 0) == rep)
env = SMWEnv(level, max_steps=10**9, stagnation_steps=10**9, **grid_kwargs(cfg))
env.through_exits = 'rooms' in r  # recorded with --through-exits: doors / pipes lead into the next room
env.reset()
for _ in range(3 * rep):
    env.step(0)
W, H, P = 512, 448, 150
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H + P}',
                       '-r', '30', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', out], stdin=subprocess.PIPE)
end = 'goal' if r['goal'] else 'exit' if r.get('exit') else ('died' if r['died'] else 'stopped')
d = k = 0  # decision index, step inside it (a room change ends the decision early, as in astar_eval)
for a in r['actions']:
    sc = r['scores'][d] if d < len(r['scores']) else [0] * 8
    room = env.room
    _, _, te, tr, _ = env.step(int(a))
    fr = Image.fromarray(np.asarray(env.render())).resize((W, H), Image.NEAREST)
    img = Image.new('RGB', (W, H + P), (20, 20, 28))
    img.paste(fr, (0, 0))
    g = ImageDraw.Draw(img)
    m = env.mario()
    g.text((8, H + 6), f'{level}  A* teacher  decision {d}  room {env.room}  x {m["x"]}  (final: {r["progress"]:.2f} {end}; v3 {r["v3"]})',
           fill=(230, 230, 230))
    best = max(sc)
    for k, s in enumerate(sc):
        x0 = 6 + k * (500 // len(sc))
        dead = s <= -1000
        h = 0 if dead else int(70 * max(0.0, s - min(0, best - 200)) / max(1.0, best - min(0, best - 200)))
        col = (240, 200, 40) if k == a else ((150, 60, 60) if dead else (90, 140, 220))
        g.rectangle([x0, H + 110 - h, x0 + 500 // len(sc) - 8, H + 110], fill=col)
        g.text((x0, H + 114), NAMES[k], fill=(255, 255, 120) if k == a else (200, 200, 200))
        g.text((x0, H + 128), 'dead' if dead else f'{s:.0f}', fill=(220, 120, 120) if dead else (170, 170, 170))
    ff.stdin.write(img.tobytes())
    k += 1
    if env.room != room or k == 4:
        d, k = d + 1, 0
    if te or tr:
        break
for _ in range(45):  # hold the last frame 1.5 s
    ff.stdin.write(img.tobytes())
ff.stdin.close()
ff.wait()
print(out, len(r['actions']), 'steps', end)
