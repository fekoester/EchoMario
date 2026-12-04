import json, numpy as np
from pathlib import Path
from scipy import sparse
from smw_readout_lab import load_episodes, attach_streams
from echomario.envs.smw_env import SMWEnv, grid_kwargs
d=Path('runs/smw/astar_v4_dev'); cfg=json.loads((d/'results.json').read_text())['config']
eps=[e for e in load_episodes(d/'data') if e['file']=='iter0_YoshiIsland2_r0']; attach_streams(eps,cfg,d/'streams',1)
e=eps[0]; st=e['stream'].toarray()
env=SMWEnv('YoshiIsland2', max_steps=3600, **grid_kwargs(cfg)); env.through_exits=True
obs,_=env.reset(options={}); env.set_render(False)
for t in range(60):
    if t%12==0 or t>=44 and t<=52: print(t, 'diff', float(np.abs(obs-st[t]).max()), 'nnz live', int((obs!=0).sum()), 'nnz stream', int((st[t]!=0).sum()))
    obs,*_=env.step(int(e['actions'][t]))
W=np.load(d/'student/ridge_res3000_fold0.npy')
F=np.load(d/'student/F_res3000.npy'); m=np.load(d/'student/meta.npz')
idx=np.nonzero(m['run']==[i for i,x in enumerate(sorted(Path(d/'data').glob('iter*_*.npz'))) if x.stem=='iter0_YoshiIsland2_r0'][0])[0]
print('offline ridge picks on YI2 r0 first 20 decisions', (F[idx[:20]]@W).argmax(1).tolist(), 'teacher', m['labels'][idx[:20]].tolist())
