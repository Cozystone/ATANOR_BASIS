"""Pricing a world, not rearing. One-hour lives moved by a smooth lot, in which what a movement does to the body changes without a word: four hidden bodies a life, each staying one to four minutes, coming back by lot.
A hidden body = which joint of the same arm answers which movement, its direction, and how far it goes. The movement copy is what was meant, not what the joints got. python d2lives.py -> out/d2lives.npy, out/d2which.npy"""
import time,numpy as np,multiprocessing as mp
from d1lives import smooth
N=27273
def life(sd):
    import toddler as T; w=T.Toddler(T.Shapes(sd,1,eyes=False),sd); w.left=10**9; g=np.random.default_rng(sd+4242); c0=w.d.ctrl[w.aid].copy(); amp=.22*(w.hi-w.lo); A=[]
    for b in range(4):
        m=np.zeros((16,16)); m[:]=0
        for grp in (range(0,2),range(2,9),range(9,16)):
            grp=list(grp); p=g.permutation(grp) if b else np.array(grp)
            for i,j in zip(grp,p): m[i,j]=(g.choice([-1,1])*g.uniform(.5,1.4)) if b else 1.
        A.append(m)
    U=smooth(g,N,1.); O=np.zeros((N,70),np.float32); W=np.zeros(N,int); t=0; b=0
    while t<N: k=int(g.uniform(60,240)/.132); W[t:t+k]=b; t+=k; b=int(g.choice([x for x in range(4) if x!=b]))
    for t,u in enumerate(U):
        c=np.clip(c0+(A[W[t]]@u)*amp,w.lo,w.hi); w.d.ctrl[w.aid]=c; w.ease[:]=w.d.ctrl; o=w.look(None,False); tc=(np.expm1(o[2][:,32:54]/50.)/10).mean(0); O[t]=np.r_[w.d.qpos[w.qa],w.d.qvel[w.va],np.log1p(tc*10),u]
    return O,W
if __name__=='__main__':
    t0=time.time()
    with mp.Pool(8) as p: R=p.map(life,range(301,309))
    np.save('out/d2lives.npy',np.stack([r[0] for r in R])); np.save('out/d2which.npy',np.stack([r[1] for r in R])); print('%.0f s'%(time.time()-t0),np.bincount(np.stack([r[1] for r in R]).ravel()))
