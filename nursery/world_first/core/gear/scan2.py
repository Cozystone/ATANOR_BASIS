"""How surely does the ring catch?  Many births, no looking for good ones."""
import numpy as np, sys
from concurrent.futures import ProcessPoolExecutor
from proto1 import *
def run(q):
    seed,kw,T=q; r=np.random.default_rng(seed+1000); toy=Toy(r); lim=int(r.integers(3)); G=Gear(seed,**kw); W=450; out=[]; se=sf=0; mv=np.zeros(3); tot=0; inside=0; amax=0
    for t in range(1,T+1):
        f,p,a,b=G.look(lambda a: toy.turn(a[lim])); se+=((f-p)**2).sum(); sf+=(f**2).sum(); mv+=np.abs(a); tot+=a[lim]; amax=max(amax,np.abs(a).max()); inside=max(inside,np.sqrt((abs(G.x)**2).sum()))
        if t%W==0: out.append((se/(sf+1e-300),mv[lim]/W,np.delete(mv,lim).mean()/W,abs(tot)/W)); se=sf=0; mv[:]=0; tot=0
    return np.array(out),amax,inside
if __name__=='__main__':
    B=int(sys.argv[1]); T=int(sys.argv[2])
    grid=[dict(rho=a,spark=b,fly=c,doubt=.1,leak=l) for a in (.01,.03) for b in (.02,.03) for c in (.1,.2) for l in (.1,.2)]
    with ProcessPoolExecutor(24) as ex: R=list(ex.map(run,[(s,g,T) for g in grid for s in range(1,B+1)],chunksize=4))
    print(f'{B} births, {T*.132/60:.0f} min each, minutes of 450 looks | share of births turning steadily (>.35 a look) in minute 2, 5, 10, 15, last | wrong, median of the last minute | tied and other limbs in the last minute | greatest movement, greatest inside')
    for i,g in enumerate(grid):
        Z=R[B*i:B*i+B]; A=np.array([z[0] for z in Z]); on=(A[:,:,3]>.35).mean(0); k=A.shape[1]
        print({a:b for a,b in g.items() if a!='doubt'},'|',np.round(on[[1,4,9,14,k-1]],2),'|',round(float(np.median(A[:,-1,0])),5),'|',np.round(A[:,-1,1].mean(),3),np.round(A[:,-1,2].mean(),3),'|',np.round(max(z[1] for z in Z),2),np.round(max(z[2] for z in Z),1))
