"""Lives in which what a movement does to the body changes without a word: four hidden bodies a life, every one of them drawn anew, coming and going by lot. Moved by a smooth lot; the movement copy is what was meant.
A hidden body = which joint of the same arm (or neck) answers which movement, its direction, and how far it goes.
python d2draw.py NAME SEED LIVES LOOKS STAYLO STAYHI [PROCS] -> out/NAME.npy [life, look, 54 felt + 16 meant], out/NAME_which.npy"""
import sys,time,numpy as np,multiprocessing as mp
from d1lives import smooth
SIZE=.4   # rad: about .3 rad of spread and .7 rad/s, a calm infant's arm. The first draw used .22 of each joint's range, which flung the shoulder by two radians and once broke the arithmetic (d2calm.py)
def body(g):
    m=np.zeros((16,16))
    for a,b in((0,2),(2,9),(9,16)):
        for i,j in zip(range(a,b),a+g.permutation(b-a)): m[i,j]=g.choice([-1,1])*g.uniform(.5,1.4)
    return m
def life(a):
    sd,N,lo,hi=a; import toddler as T
    w=T.Toddler(T.Shapes(sd,1,eyes=False),sd); w.left=10**9; g=np.random.default_rng(sd+4242); c0=w.d.ctrl[w.aid].copy(); amp=np.minimum(SIZE,.18*(w.hi-w.lo)); A=[body(g) for _ in range(4)]
    U=smooth(g,N,1.); O=np.zeros((N,70),np.float32); W=np.zeros(N,np.int8); t=0; b=0
    while t<N: k=int(g.uniform(lo,hi)/.132); W[t:t+k]=b; t+=k; b=int(g.choice([x for x in range(4) if x!=b]))
    for t,u in enumerate(U):
        c=np.clip(c0+(A[W[t]]@u)*amp,w.lo,w.hi); w.d.ctrl[w.aid]=c; w.ease[:]=w.d.ctrl; o=w.look(None,False); tc=(np.expm1(o[2][:,32:54]/50.)/10).mean(0); O[t]=np.r_[w.d.qpos[w.qa],w.d.qvel[w.va],np.log1p(tc*10),u]
    return O,W
if __name__=='__main__':
    nm=sys.argv[1]; s0,L,N=map(int,sys.argv[2:5]); lo,hi=map(float,sys.argv[5:7]); t0=time.time()
    with mp.Pool(int(sys.argv[7]) if len(sys.argv)>7 else 16) as p: R=p.map(life,[(s0+i,N,lo,hi) for i in range(L)],chunksize=1)
    O=np.stack([r[0] for r in R]); np.save(f'out/{nm}.npy',O); np.save(f'out/{nm}_which.npy',np.stack([r[1] for r in R])); print(nm,O.shape,np.isfinite(O).all(),'%.0f s'%(time.time()-t0),flush=True)
