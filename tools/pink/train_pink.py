import sys, json, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/home/claude/project/src')
import eval_pink as E
from train import CMAES
B=dict(road_width_m=0.22, road_width_tol=1.2, dash_max_elong=6.5, dash_min_elong=1.4, board_mode=True)
SPACE={"board_kernel":(11,31),"board_contrast":(15.,60.),"board_dash_min":(0.003,0.02),"board_dash_max":(0.05,0.13),
 "board_dash_width":(0.015,0.06),"board_start_dist":(0.15,0.45),"board_start_side":(0.06,0.25),"board_link_max":(0.08,0.22),
 "board_turn_deg":(30.,80.),"board_min_gap":(0.0,0.025),"board_max_dist":(0.35,0.9)}
N=list(SPACE); LO=np.array([SPACE[n][0] for n in N]); HI=np.array([SPACE[n][1] for n in N])
def P(z):
    x=LO+np.clip(z,0,1)*(HI-LO); p=dict(B)
    for n,v in zip(N,x): p[n]=(int(round(v))|1) if n=='board_kernel' else float(v)
    return p
from lane_detection import DetectorConfig
d=DetectorConfig(); z0=np.array([(getattr(d,n)-SPACE[n][0])/(SPACE[n][1]-SPACE[n][0]) for n in N])
def score(rows,which):
    e=[r[3] for r in rows if r[1] and ((r[0] in E.HELD)==(which=='held'))]; return float(np.mean(e)), float(np.mean(np.array(e)<3))
es=CMAES(z0,0.2,10,seed=5)
with ProcessPoolExecutor(2) as pool:
    p0=P(z0); r0=E.evaluate(p0,pool); best=(score(r0,'tune')[0],p0)
    print('start tune %.2f held %.2f'%(score(r0,'tune')[0],score(r0,'held')[0]),flush=True)
    for g in range(12):
        t=time.time(); xs=es.ask(); pops=[P(x) for x in xs]; f=[score(E.evaluate(p,pool),'tune')[0] for p in pops]
        es.tell(xs,[-v for v in f]); k=int(np.argmin(f))
        if f[k]<best[0]: best=(f[k],pops[k])
        print(f'gen {g+1}: best {f[k]:.3f} so far {best[0]:.3f} ({time.time()-t:.0f}s)',flush=True)
    rb=E.evaluate(best[1],pool)
    print('BEFORE tune %.2f cm %.0f%% | held %.2f cm %.0f%%'%(*score(r0,'tune'),*score(r0,'held')))
    print('AFTER  tune %.2f cm %.0f%% | held %.2f cm %.0f%%'%(*score(rb,'tune'),*score(rb,'held')))
json.dump(best[1],open('best_pink.json','w'),indent=1)
