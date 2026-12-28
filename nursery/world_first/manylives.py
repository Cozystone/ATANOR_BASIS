"""Longer lives with many bodies (12-28, at auditor H's word): 2,400 looks (5 min), 300 strokes of 8 looks by lot.  Up to six bodies (five movements of 32 each, new ones wholly unlike the one before); one lasts 20 to 50 strokes, then, half and half, a new one or one lived in before.  Nothing tells it.  An absence may be a few dozen strokes or two hundred.
python manylives.py NAME SEED LIVES -> out/many_NAME.npz: B feeling, D doings, W which body at each stroke, J the bodies"""
import sys,time,numpy as np,tiny; T,N=2400,6
def f(x):
    import toddler as Q; seeds,s0=x; sh=Q.Shapes(s0,eyes=False); R=[]
    for sd in seeds:
        w=Q.Toddler(sh,sd); w.left=10**9; g=np.random.default_rng(10**10+sd); J=[w.real.copy()]; W=np.empty(T//8,np.int8); k=0; now=0; key=lambda j:[int(a*2+(b>0)) for a,b in j]
        for _ in range(N-1): p=g.permutation([m for m in range(32) if m not in key(J[-1])])[:5]; J.append(np.stack([p//2,(p%2)*2-1],1))
        met=1
        while k<len(W):
            n=int(g.integers(20,51)); W[k:k+n]=now; k+=n; back=[i for i in range(met) if i!=now]
            if met<N and(not back or g.random()<.5): now=met; met+=1
            else: now=int(g.choice(back))
        B=np.empty((T,54),np.float32); D=np.empty(T,np.int8); a=0
        for t in range(T):
            if t%8==0: w.real=J[W[t//8]].copy(); a=int(g.integers(5))
            B[t]=tiny.feel(w.look(a,False)); D[t]=a
        R.append((B.astype(np.uint8),D,W,np.stack(J)))
    return R
if __name__=='__main__':
    import multiprocessing as mp; nm,seed,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); t=time.time()
    with mp.Pool(5) as p: X=sum(p.imap(f,[([seed*1_000_000+i for i in k],seed*1000+q) for q,k in enumerate(np.array_split(np.arange(n),max(n//10,1)))]),[])
    np.savez(tiny.O+f'many_{nm}.npz',**{k:np.stack([np.array(x[i]) for x in X]) for i,k in enumerate(('B','D','W','J'))}); print(nm,n,'lives',round(time.time()-t),'s')
