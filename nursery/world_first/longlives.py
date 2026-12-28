"""Long lives in which the body changes and comes back (12-28), for the tiny brains.  960 looks (2 min), strokes of 8 looks by lot.  At a moment between looks 240 and 400 the five movements silently become five others (other joints, other ways); at a moment between 560 and 720 the first five come back.  Nothing tells it.
python longlives.py NAME SEED LIVES -> out/long_NAME.npz: feeling, doings, the two moments, the joints"""
import sys,time,os,numpy as np,tiny; THIRD=bool(os.environ.get('THIRD'))      # THIRD: at the second moment five new movements come instead of the first ones; the same life up to there
def f(x):
    import toddler as T; seeds,s0=x; sh=T.Shapes(s0,eyes=False); R=[]
    for sd in seeds:
        w=T.Toddler(sh,sd); w.left=10**9; g=np.random.default_rng(10**10+sd); c1,c2=int(g.integers(30,51))*8,int(g.integers(70,91))*8; one=w.real.copy(); p=g.permutation([k for k in range(32) if not any(k//2==a and (k%2)*2-1==b for a,b in one)])[:5]; two=np.stack([p//2,(p%2)*2-1],1); p=np.random.default_rng(10**11+sd).permutation([k for k in range(32) if not any(k//2==a and (k%2)*2-1==b for a,b in [*one,*two])])[:5]; three=np.stack([p//2,(p%2)*2-1],1); B=np.empty((960,54),np.float32); D=np.empty(960,np.int8); a=0
        for t in range(960):
            if t==c1: w.real=two
            if t==c2: w.real=three if THIRD else one
            if t%8==0: a=int(g.integers(5))
            B[t]=tiny.feel(w.look(a,False)); D[t]=a
        R.append((B.astype(np.uint8),D,(c1,c2),np.stack([one,two,three if THIRD else one])))
    return R
if __name__=='__main__':
    import multiprocessing as mp; nm,seed,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); t=time.time()
    with mp.Pool(5) as p: X=sum(p.imap_unordered(f,[([seed*1_000_000+i for i in k],seed*1000+q) for q,k in enumerate(np.array_split(np.arange(n),max(n//10,1)))]),[])
    np.savez(tiny.O+f'long_{nm}.npz',**{k:np.stack([np.array(x[i]) for x in X]) for i,k in enumerate(('B','D','C','J'))}); print(nm,n,'lives',round(time.time()-t),'s')
