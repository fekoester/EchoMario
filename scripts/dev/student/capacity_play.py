"""Capacity test: the CNN trained with smw_cnn_train.py --all plays its own training levels from the teacher start;
first step where its actions differ from the teacher run.  PYTHONPATH=scripts .venv/bin/python scripts/dev/student/capacity_play.py 6"""
import json, sys, numpy as np, multiprocessing as mp
from pathlib import Path
from smw_imitation import job, play
from smw_cnn import CNNPolicy
d=Path('runs/smw/astar_v4_dev'); out=d/'student'
cfg=json.loads((d/'results.json').read_text())['config']
z=np.load(out/'cap_all.npz',allow_pickle=True); pol=CNNPolicy({n[2:]:z[n] for n in z.files if n.startswith('w:')}, json.loads(str(z['kw'])))
summ={(s['level'],s['rep']):s for s in json.load(open(d/'collect_summary.json'))}
levels=sorted({k[0] for k in summ})
def run(lv):
    t=np.load(d/'data'/f'iter0_{lv}_r0.npz'); ta=t['actions']
    r=play(job(lv,cfg,'input',pol,max_steps=3600,through_exits=True,record=True))
    sa=r['record']['actions']; n=min(len(sa),len(ta)); dv=np.nonzero(sa[:n]!=ta[:n])[0]
    return lv, r['progress'], r['reached_goal'], r['died'], int(dv[0]) if len(dv) else n, len(ta), summ[(lv,0)]['progress'], summ[(lv,0)]['goal']
with mp.get_context('fork').Pool(int(sys.argv[1])) as p:
    res=p.map(run, levels, chunksize=1)
for r in res: print('%-18s student %.3f goal %d died %d | first diff at step %4d of %4d | teacher %.3f goal %d'%r)
print('student mean %.3f goals %d | teacher mean %.3f goals %d'%(np.mean([r[1] for r in res]),sum(r[2] for r in res),np.mean([r[6] for r in res]),sum(r[7] for r in res)))
