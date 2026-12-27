"""Step three, priced: a wanted moment and the movement that leads there.  From one same moment in a world never lived, each of the body's five movements is held for sixteen looks; one of the five ends is the wanted one.  Which movement would the child make?  blind .20"""
import numpy as np, multiprocessing as mp; from worlds import KEPT, lived; from bodies import Body
import os; WHOLE=int(os.environ.get('WHOLE',0))
def whole(w):
    # a hand that carries each movement through (WHOLE looks), going round its five in an order drawn anew each round
    if w.hold<=0:
        if not w.bag: w.bag=list(w.g.permutation(5))
        w.now=int(w.bag.pop()); w.hold=WHOLE
    w.hold-=1; return w.now
def one(x):
    names,seed,warm,hold=x; g=np.random.default_rng(seed)
    while True:
        w=Body([names[g.integers(len(names))]],int(g.integers(1<<30)),True); w.left=10**9; w.rest=.1; E,A,D=[],[],[]
        if WHOLE: w.next=lambda w=w: whole(w); w.hold=0; w.bag=[]; w.next()
        for _ in range(warm): e,a,d=w.move(w.now); E.append(e); A.append(a); D.append(d); w.next()
        for _ in range(3):
            st=w.ale.cloneState(include_rng=True); tail=w.tail.copy(); BE,BA=[],[]
            for i in range(5):
                w.ale.restoreState(st); w.tail=tail.copy(); o=[w.move(i)[:2] for _ in range(hold)]; BE.append(np.stack([z[0] for z in o])); BA.append(np.stack([z[1] for z in o]))
            w.ale.restoreState(st); w.tail=tail.copy(); BE,BA=np.stack(BE),np.stack(BA); last=BE[:,-1].astype(int)
            if min((np.abs(last[i]-last[j]).max(2)>40).sum() for i in range(5) for j in range(i))>=6: return np.stack(E),np.stack(A),np.array(D),w.name5.copy(),BE,BA,w.name
            for _ in range(15): e,a,d=w.move(w.now); E.append(e); A.append(a); D.append(d); w.next()
            E,A,D=E[15:],A[15:],D[15:]
def branches(names,seed,n,warm=240,hold=16,procs=6):
    with mp.Pool(procs) as p: return p.map(one,[(names,seed*100000+i,warm,hold) for i in range(n)],chunksize=2)
if __name__=='__main__':
    import sys,pickle,os; f=f'D:/ATANOR-experiments/world-first/out/want_{sys.argv[1]}.pkl'; X=branches(KEPT,int(sys.argv[1]),int(sys.argv[2]),*(int(k) for k in sys.argv[3:])); pickle.dump(X,open(f,'wb')); print(len(X),'moments; worlds',len({x[-1] for x in X}))
