"""Eight one-hour lives moved by a smooth lot, body only, for the killing test of design D1, with exam clips of four kinds. Clip kinds, sizes and seeds fixed before any reading.
python d1lives.py -> out/d1lives.npy  [life, look, 54 felt + 16 movement copy]"""
import sys,time,numpy as np,multiprocessing as mp
N,M=27273,2700
def smooth(g,T,tau,n=16):
    a=np.exp(-.132/tau); x=np.zeros((T,n)); v=g.normal(size=n); y=v.copy()
    for t in range(T): v=a*v+np.sqrt(1-a*a)*g.normal(size=n); y=.6*y+.4*v; x[t]=y
    return x
def life(sd):
    import toddler as T; w=T.Toddler(T.Shapes(sd,1,eyes=False),sd); w.left=10**9; g=np.random.default_rng(sd+777); c0=w.d.ctrl[w.aid].copy(); amp=.22*(w.hi-w.lo)
    held=np.zeros((M,16))
    for t in range(0,M,12): held[t:t+12]=held[t-1] if t else 0; held[t:t+12,g.integers(16)]=g.normal()*1.3
    k=np.arange(M)[:,None]*.132; sweep=1.4*np.sin(2*np.pi*k/g.uniform(4,12,16)+g.uniform(0,6.28,16))
    U=np.concatenate([smooth(g,N,1.),smooth(g,M,1.),smooth(g,M,.35),sweep,held]); O=np.zeros((len(U),70),np.float32)
    for t,u in enumerate(U):
        c=np.clip(c0+u*amp,w.lo,w.hi); w.d.ctrl[w.aid]=c; w.ease[:]=w.d.ctrl; o=w.look(None,False); tc=(np.expm1(o[2][:,32:54]/50.)/10).mean(0); O[t]=np.r_[w.d.qpos[w.qa],w.d.qvel[w.va],np.log1p(tc*10),(c-c0)/amp]
    return O
if __name__=='__main__':
    t0=time.time()
    with mp.Pool(8) as p: R=np.stack(p.map(life,range(201,209)))
    np.save('out/d1lives.npy',R); print(R.shape,np.isfinite(R).all(),'%.0f s'%(time.time()-t0))
