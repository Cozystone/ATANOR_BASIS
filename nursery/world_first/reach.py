"""Which resting posture brings the hand among the things?  Share of looks in which a thing is moved, by posture (physics only, no picture)."""
import numpy as np,arm,multiprocessing as mp
class Blind:
    def update_scene(s,*a): pass
    def render(s): return np.zeros((64,64,3),np.uint8)
def one(x):
    P,sd=x; g=np.random.default_rng(sd); S=type('S',(),{})(); S.m=[arm.build(g) for _ in range(2)]; S.r=[Blind()]*2; touch=off=n=0
    for k in range(10):
        w=arm.Arm(S,sd*100+k); w.left=10**9; w.ease[1:4]=np.array(P)+g.uniform(-.25,.25,3)
        for t in range(150):
            q=w.d.qpos[6:].reshape(-1,7)[:,:3].copy(); w.next(); w.look(w.now); m=np.linalg.norm(w.d.qpos[6:].reshape(-1,7)[:,:3]-q,axis=1)[w.there]
            if t>=30: touch+=(m>.002).any(); n+=1
        p=w.d.qpos[6:].reshape(-1,7)[w.there]; off+=(np.abs(p[:,0])>.37).any() or (p[:,1]<-.54).any() or (p[:,2]<0).any()
    return P,touch/n,off/10
if __name__=='__main__':
    Ps=[(-1.9,1.6,.8),(-1.5,1.3,.9),(-1.2,1.1,.9),(-1.2,1.3,.6),(-.9,.9,.8),(-1.5,1.0,1.2),(-1.0,1.3,.4)]
    with mp.Pool(7) as p: R=p.map(one,[(P,s) for P in Ps for s in (1,2)],chunksize=1)
    for P in Ps: v=[r for r in R if r[0]==P]; print(P,'a thing moves in %.2f of looks | something left the table in %.2f of lives'%(np.mean([x[1] for x in v]),np.mean([x[2] for x in v])),flush=True)
