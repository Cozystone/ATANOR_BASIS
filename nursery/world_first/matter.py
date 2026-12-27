"""Priced before anything is built (12-28): does a movement of mine do something, against doing nothing, and can one life know which?
Worlds never lived in rearing.  A life of 240 looks, a movement drawn evenly every 8 looks.  At looks 120,150,...,240 the world is forked six ways: each of the five movements held 8 looks, and no button at all.  Effect of a movement = dots that end up different from the no-button fork.
What could be known of the effects at look 240: (a) by one who forked at the four moments before (more than any life can have), (b) by a tally of how much moved in this life under each movement, plain and by likeness to now.  No child, no neurons.
python matter.py SEED LIVES"""
import sys,numpy as np,multiprocessing as mp,time
def one(x,full=False):
    from bodies import Body; from worlds import KEPT; s,k=x; w=Body([KEPT[k%16]],s,True); w.left=10**9; g=np.random.default_rng(s+1); E,D,F=[],[],[]; a=0; S=[]
    for t in range(241):
        if t in (120,150,180,210,240):
            st=w.ale.cloneState(include_rng=True); tail=w.tail.copy(); r=[]
            for i in range(6):
                w.ale.restoreState(st); w.tail=tail.copy()
                for _ in range(8): f=w.look(int(w.real[i]) if i<5 else 0)[0]
                r.append(f.astype(np.int16))
            w.ale.restoreState(st); w.tail=tail; F.append([(np.abs(r[i]-r[5]).max(2)>40).sum() for i in range(5)])
        if t%8==0: a=int(g.integers(5))
        o=w.move(a); E.append(o[0]); S.append(o[1]); D.append(a)
    if full: return np.stack(E[:240]),np.stack(S[:240]),np.array(D[:240]),w.name5.copy(),np.array(F,float),w.name
    z=np.stack(E[:240]).astype(np.float32).reshape(240,32,2,32,2,3).mean((2,4)).reshape(240,-1); d=np.array(D[:240])[1:]; much=np.abs(z[1:]-z[:-1]).mean(1); far=((z[:-1]-z[-1])**2).sum(1); W=np.exp(-(far-far.min())/(np.median(far)+1e-6)/.3)+1e-6
    f=lambda W:np.array([(W[d==i]*much[d==i]).sum()/W[d==i].sum() if (d==i).any() else 0 for i in range(5)]); return np.array(F,float),f(np.ones(239)),f(W),w.name,int((w.real==0).any())
if __name__=='__main__':
    seed,n=int(sys.argv[1]),int(sys.argv[2]); t0=time.time()
    with mp.Pool(6) as p: X=p.map(one,[(seed*100000+i,i) for i in range(n)],chunksize=2)
    F=np.stack([x[0] for x in X]); nm=np.array([x[3] for x in X]); last=F[:,4]; ws=sorted(set(nm)); g=np.random.default_rng(0); print(n,'lives',round(time.time()-t0),'s | movements that end up different from doing nothing (6 dots or more): %.2f | all five nothing: %.2f of moments'%((last>=6).mean(),(last<6).all(1).mean()))
    ok=(last.max(1)>=6)&(last.max(1)>last.min(1))
    def tell(k,P):
        P=P+g.random(P.shape)*1e-6; best=P.argmax(1); gain=last[np.arange(n),best]/np.maximum(last.mean(1),1e-9); hit=np.array([last[i,best[i]]>=6 for i in range(n)]); pairs=np.array([np.mean([(P[i,a]>P[i,b])==(last[i,a]>last[i,b]) for a in range(5) for b in range(a) if last[i,a]!=last[i,b]] or [np.nan]) for i in range(n)])
        o=[]
        for v in (gain,hit.astype(float),pairs): m=np.array([np.nanmean(v[(nm==w)&ok]) for w in ws if ((nm==w)&ok).any()]); o+=[m.mean(),m.std(ddof=1)/len(m)**.5]
        print(f'{k:42s} effect of its choice against the mean of five {o[0]:.2f}+-{o[1]:.2f} | does something {o[2]:.2f}+-{o[3]:.2f} | of two, which does more {o[4]:.2f}+-{o[5]:.2f}')
    print(ok.sum(),'moments asked,',len(set(nm[ok])),'worlds'); tell('by lot',g.random((n,5))); tell('forked at the moment before',F[:,3]); tell('forked at four moments before',F[:,:4].mean(1)); tell('tally of how much moved',np.stack([x[1] for x in X])); tell('the same, by likeness to now',np.stack([x[2] for x in X])); tell('the truth',last)
