"""How big should a movement be? A few five-minute lives at several sizes: how fast the joints go, how often the body is felt, whether the arithmetic holds."""
import numpy as np,multiprocessing as mp
import d2draw
from d1lives import smooth
def one(a):
    sd,A=a; import toddler as T; w=T.Toddler(T.Shapes(sd,1,eyes=False),sd); w.left=10**9; g=np.random.default_rng(sd); c0=w.d.ctrl[w.aid].copy(); amp=np.minimum(A,.18*(w.hi-w.lo)) if A<2 else .22*(w.hi-w.lo); M=d2draw.body(g); U=smooth(g,2273,1.); O=[]
    for u in U: c=np.clip(c0+(M@u)*amp,w.lo,w.hi); w.d.ctrl[w.aid]=c; w.ease[:]=w.d.ctrl; o=w.look(None,False); O.append(np.r_[w.d.qpos[w.qa],w.d.qvel[w.va],np.log1p((np.expm1(o[2][:,32:54]/50.)/10).mean(0)*10),c])
    return np.array(O)
if __name__=='__main__':
    with mp.Pool(16) as p:
        for A in(.25,.4,.6,9.):
            R=np.stack(p.map(one,[(700+i,A) for i in range(16)])); q,v,s,c=R[...,:16],R[...,16:32],R[...,32:54],R[...,54:]; print(f'size {A}: joint spread {q.std(1).mean():.2f} rad, speed spread {v.std((0,1)).mean():.2f}, 99.9% {np.percentile(np.abs(v),99.9):.1f} rad/s, largest step {np.abs(np.diff(q,axis=1)).max():.1f} | skin felt in {(s>.05).any(-1).mean():.2f} of looks, places a life {((s>.05).mean(1)>.01).sum(1).mean():.1f} of 22, changes of touch a minute {((np.diff((s>.05).astype(int),axis=1)!=0).sum((1,2))/5).mean():.0f} | joint behind its order {np.abs(q-c).mean():.2f} rad',flush=True)
