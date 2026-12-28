"""Lives with sixteen movements (12-29): 60 strokes; at a moment between 15 and 45 some of the names (a share by lot, 0 to all) come to mean other movements.  The hand here is not the child's: by lot, of many habits (some repeat themselves, some go round), so that the net has met lives of every sort before it has its own hand.
python lives16.py NAME SEED LIVES -> out/six_NAME.npz: B feelings, D doings a stroke, C when, H which names"""
import sys,time,numpy as np,tiny; NN,ST=16,60
def f(x):
    import toddler as Q; seeds,s0=x; sh=Q.Shapes(s0,eyes=False); R=[]
    for sd in seeds:
        w=Q.Toddler(sh,sd); w.left=10**9; g=np.random.default_rng(10**10+sd); p=g.permutation(32); r=np.stack([p//2,(p%2)*2-1],1); w.real=r[:NN].copy(); at=int(g.integers(15,46)); h=np.flatnonzero(g.random(NN)<g.random()); rep,rnd=g.random(2)*np.array([.6,1.]); C=np.zeros(NN); B=[tiny.feel(w.look(None,False)) for _ in range(8)]; D=[]; a=0
        for k in range(ST):
            if k==at: w.real[h]=r[NN:NN+len(h)]
            if not(k and g.random()<rep): a=int((C+g.random(NN)*.5).argmin()) if g.random()<rnd else int(g.integers(NN))
            C[a]+=1; D.append(a); B+=[tiny.feel(w.look(a,False)) for _ in range(8)]
        H=np.zeros(NN,bool); H[h]=1; R.append((np.array(B).astype(np.uint8),np.array(D,np.int8),at,H))
    return R
if __name__=='__main__':
    import multiprocessing as mp,os; nm,seed,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); t=time.time()
    with mp.Pool(int(os.environ.get('PROCS','14'))) as p: X=sum(p.imap(f,[([seed*1_000_000+i for i in k],seed*1000+q) for q,k in enumerate(np.array_split(np.arange(n),max(n//10,1)))]),[])
    np.savez(tiny.O+f'six_{nm}.npz',**{k:np.stack([np.array(x[i]) for x in X]) for i,k in enumerate('BDCH')}); print(nm,n,'lives',round(time.time()-t),'s')
