import sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/home/claude/project/src')
import lane_detection as LD, eval_real as ER
from geometry import CameraGeometry
from dataclasses import replace
fr=json.load(open('/home/claude/lab2/labels_pink.json'))['frames']
HELD={'run4'}
def run(a):
    i,params=a
    d=np.load(f'/home/claude/lab2/cache/{i:03d}.npz'); det=LD.LaneDetector(replace(LD.DetectorConfig(),**params)); r=None
    for im in d['imgs']: r=det.detect(im)
    f=fr[i]; has=f['points'] is not None and len(f['points'])>=2
    if not has: return (str(d['run']),False,r.path is not None,None)
    if r.path is None: return (str(d['run']),True,False,10.0)
    c=ER.compare(r,f['points'],tuple(int(v) for v in d['shape']),CameraGeometry())
    e=10.0 if (not c or not np.isfinite(c[1])) else min(float(c[1]),10.0)
    return (str(d['run']),True,True,e)
def evaluate(params,pool):
    return list(pool.map(run,[(i,params) for i in range(len(fr))],chunksize=4))
def summary(rows):
    out={}
    for name,sel in [('tune',lambda r:r[0] not in HELD),('held',lambda r:r[0] in HELD),('all',lambda r:True)]:
        R=[r for r in rows if sel(r) and r[1]]; e=np.array([r[3] for r in R])
        out[name]='n=%d mean %.2f med %.2f good %.0f%% found %.0f%%'%(len(R),e.mean(),np.median(e),100*np.mean(e<3),100*np.mean([r[2] for r in R]))
    return out
if __name__=='__main__':
    B=dict(road_width_m=0.22, road_width_tol=1.2, dash_max_elong=6.5, dash_min_elong=1.4)
    cfgs={'default (fix4)':{}, 'board cfg (fix7/8)':B, 'board_mode (fix9)':dict(B,board_mode=True)}
    with ProcessPoolExecutor(2) as pool:
        for n,p in cfgs.items():
            s=summary(evaluate(p,pool)); print(n); [print('   ',k,v) for k,v in s.items()]
