"""Render a student playing alone as an mp4: game screen (2x) and a panel with the student's value for every
button at each decision (chosen button highlighted). The student is a ridge readout on the reservoir (.npy)
or a CNN (.npz from smw_cnn_train.py). Videos show the game: keep them out of git (ROM-derived).

   PYTHONPATH=scripts .venv/bin/python scripts/dev/student/student_video.py runs/smw/dagger_v4_f1/ridge_r1.npy \
       LF1 out.mp4 [noop]"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from smw_imitation import grid_kwargs, student_values

from echomario.envs.smw_env import SMWEnv
from echomario.imitation import FeatureMap

NAMES = ['idle', 'right', 'run', 'jump', 'R+jump', 'run+jump', 'left', 'L+jump', 'up', 'down']
cfg = json.load(open('runs/smw/v3_all/results.json'))['config']
wpath, level, out = sys.argv[1:4]
noop = int(sys.argv[4]) if len(sys.argv) > 4 else 0
if wpath.endswith('.npz') and 'ctx' in json.loads(str(np.load(wpath, allow_pickle=True)['kw'])):
    from smw_transformer import TransformerPolicy
    z = np.load(wpath, allow_pickle=True)
    w = TransformerPolicy({n[2:]: z[n] for n in z.files if n.startswith('w:')}, json.loads(str(z['kw'])))
    mode, kind = 'input', 'transformer (last 4 s)'
elif wpath.endswith('.npz'):
    from smw_dagger_v4 import load_cnn
    w, mode, kind = load_cnn(Path(wpath)), 'input', 'CNN'
else:
    w, mode, kind = np.load(wpath), 'reservoir', 'reservoir 3000 + ridge'
env = SMWEnv(level, max_steps=3600, **grid_kwargs(cfg))
env.through_exits = True
obs, _ = env.reset()
for _ in range(noop):
    obs, *_ = env.step(0)
env.track.steps = env.track.since_progress = 0
env.set_render(True)
fm = FeatureMap(cfg, env.obs_dim, mode)
fm.reset()
if hasattr(w, 'reset'):
    w.reset()
W, H, P = 512, 448, 150
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H + P}',
                       '-r', '30', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', out], stdin=subprocess.PIPE)
step, a, v, d = 0, 0, np.zeros(len(NAMES)), 0
while True:
    f = fm.step(obs)
    if hasattr(w, 'observe'):
        w.observe(f)
    if step % 4 == 0:
        v = student_values(f, w)
        a, d = int(np.argmax(v)), d + 1
    obs, _, te, tr, info = env.step(a)
    step += 1
    fr = Image.fromarray(np.asarray(env.render())).resize((W, H), Image.NEAREST)
    img = Image.new('RGB', (W, H + P), (20, 20, 28))
    img.paste(fr, (0, 0))
    g = ImageDraw.Draw(img)
    g.text((8, H + 6), f'{level}  student: {kind}  decision {d}  room {env.room}  progress {info["progress"]:.2f}',
           fill=(230, 230, 230))
    lo, hi = float(v.min()), float(v.max())
    for k, s in enumerate(v):
        x0 = 6 + k * (500 // len(v))
        h = int(70 * (s - lo) / max(1e-6, hi - lo))
        g.rectangle([x0, H + 110 - h, x0 + 500 // len(v) - 8, H + 110], fill=(240, 200, 40) if k == a else (90, 140, 220))
        g.text((x0, H + 114), NAMES[k], fill=(255, 255, 120) if k == a else (200, 200, 200))
        g.text((x0, H + 128), f'{s:.2f}', fill=(170, 170, 170))
    ff.stdin.write(img.tobytes())
    if te or tr:
        break
end = 'goal' if info['reached_goal'] else 'died' if info['died'] else 'stopped'
for _ in range(45):
    ff.stdin.write(img.tobytes())
ff.stdin.close()
ff.wait()
print(out, step, 'steps', end, f'progress {info["progress"]:.2f}')
