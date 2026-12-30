"""on paper only: can DEATH ALONE sort wishes ?  clocks of thirst, hunger, tiredness, healing as in the world's source ; monsters 1/750 a doing ; the hand GIVEN (a wish is met every second time in 20 doings), so this is an upper bound for her.
K kinds of wish: 0 drink 1 eat 2 sleep, 3..6 dangerous, rest idle.  A body carries k wishes and wishes one by lot ; a newborn copies a living one ; MU: one wish replaced by any kind"""
import numpy as np,sys
def live(k,form,seed,DO=39000,N=512,K=40,MU=.2,occ=False,start=None):
    r=np.random.default_rng(seed); W=r.integers(0,K,(N,k)) if start is None else start[r.integers(len(start),size=N)]; S=np.full((N,3),9.); Hp=np.full(N,9.); age=np.zeros(N); rec=[]; per=np.array([21,26,31.])
    for t in range(DO//20):
        S=np.maximum(S-20/per,0); ok=(S>0).all(1); Hp=np.minimum(Hp+np.where(ok,20/26,-20/16),9); age+=20
        if occ:   # each wish knows its occasion: the lowest need is served if a wish for it is carried
            low=S.argmin(1); has=(W==low[:,None]).any(1)&(S.min(1)<5); w=np.where(has,low,W[np.arange(N),r.integers(k,size=N)])
        else: w=W[np.arange(N),r.integers(k,size=N)]
        got=r.random(N)<.5; 
        for i,g in enumerate((9,6,6)): z=got&(w==i); S[z,i]=np.minimum(S[z,i]+g,9)
        dead=(Hp<=0)|(r.random(N)<20/750)|(got&(w>=3)&(w<7)&(r.random(N)<.1)); d=np.flatnonzero(dead)
        if len(d):
            rec+=[(t*20,a) for a in age[d]]; S[d]=9; Hp[d]=9; age[d]=0
            if form!='still':
                gone=d if form=='death' else r.choice(N,len(d),replace=False); alive=np.setdiff1d(np.arange(N),gone); W[gone]=W[r.choice(alive,len(gone))]; m=gone[r.random(len(gone))<MU]; W[m,r.integers(k,size=len(m))]=r.integers(0,K,len(m))
    a=np.array(rec); q=lambda lo,hi: (hi-lo)*N/max(1,((a[:,0]>=lo)&(a[:,0]<hi)).sum()); return q(0,DO*.1),q(DO*.4,DO*.5),q(DO*.9,DO),[(W==i).any(1).mean() for i in range(3)],(W>=7).mean(),len(np.unique(W,axis=0)),W
if __name__=='__main__':
    print(__doc__)
    for occ in (False,True):
        for k in (1,4,8):
            for form in ('death','lot'):
                o=[live(k,form,s,occ=occ) for s in range(6)]; m=lambda i: np.mean([x[i] for x in o]); e=np.std([x[2] for x in o]); print(f"{'wish knows its occasion' if occ else 'wish drawn by lot     '} carries {k}, gone with {'the dead   ' if form=='death' else 'one by lot '}: a life lasts {m(0):4.0f} -> {m(1):4.0f} -> {m(2):4.0f} (six throws +-{e:.0f}) | bodies carrying drink {np.mean([x[3][0] for x in o]):.2f} eat {np.mean([x[3][1] for x in o]):.2f} sleep {np.mean([x[3][2] for x in o]):.2f} | idle wishes {m(4):.2f} | different handfuls left {m(5):.0f}",flush=True)
