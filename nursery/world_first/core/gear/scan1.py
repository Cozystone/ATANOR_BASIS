import numpy as np, sys, itertools
from concurrent.futures import ProcessPoolExecutor
from proto1 import *
def run(q):
    seed,kw,T=q; r=np.random.default_rng(seed+1000); toy=Toy(r); lim=int(r.integers(3)); G=Gear(seed,**kw); se=sf=0; mv=np.zeros(3); tot=0; n=0; back=0
    for t in range(T):
        f,p,a,b=G.look(lambda a: toy.turn(a[lim]))
        if t>=T-3000: se+=((f-p)**2).sum(); sf+=(f**2).sum(); mv+=np.abs(a); tot+=a[lim]; n+=1
    o=np.delete(mv,lim).mean()/n; return se/(sf+1e-300),mv[lim]/n,o,abs(tot)/n
if __name__=='__main__':
    grid=[dict(rho=a,spark=.02,fly=c,doubt=d,leak=l) for a in (.01,.03) for c in (.05,.1) for d in (0.,.1,1.,10.) for l in (.03,.1)]
    jobs=[(s,g,9000) for g in grid for s in range(1,7)]
    with ProcessPoolExecutor(12) as ex: R=list(ex.map(run,jobs))
    print('last 3000 looks of 9000 (20 min): wrong (median) | tied limb moves, others move | steady turning per look, six births')
    for i,g in enumerate(grid):
        z=np.array(R[6*i:6*i+6]); print(g,'|',round(float(np.median(z[:,0])),4),'|',np.round(z[:,1].mean(),3),np.round(z[:,2].mean(),3),'|',np.round(z[:,3],2))
