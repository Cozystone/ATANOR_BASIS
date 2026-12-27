"""A new body at every stay (12-27).  In step two's first look the child learnt by heart what each button does in each of 72 worlds (.70 there) and hardly found it out in new ones (.56).  Here nothing can be learnt by heart: at every stay it gets five movements of the eighteen, under names drawn anew, and the world may be mirrored or have its colours changed about.  What a movement does can only be known by trying it during the stay.
The hand still moves by itself (restless, held 1 to 16 looks), now among its five."""
import os, numpy as np, multiprocessing as mp; STAY=float(os.environ.get('STAY',1)); HOLD=float(os.environ.get('HOLD',17)); from worlds import World, Many, KEPT, lived
class Body(World):
    def __init__(s,names,seed,plain=False): s.plain=plain; super().__init__(names,seed)
    def go(s):
        super().go(); s.left=int(s.left*STAY); g=s.g; s.real=g.choice(18,5,replace=False); s.name5=g.choice(18,5,replace=False); s.flip=not s.plain and g.random()<.5; s.col=np.arange(3) if s.plain or g.random()<.3 else g.permutation(3); s.neg=not s.plain and g.random()<.15; s.rest=g.random()*.4; s.hold=0; s.next()
    def next(s):
        if s.hold<=0: s.now=0 if s.g.random()<s.rest else int(s.g.integers(5)); s.hold=int(np.exp(s.g.random()*np.log(HOLD)))
        s.hold-=1; return s.now
    def dress(s,f): f=f[:,::-1] if s.flip else f; f=f[...,s.col]; return np.ascontiguousarray(255-f if s.neg else f)
    def move(s,i):
        """one look, the i-th of the five movements; gives back sight, sound, the name of the movement made"""
        n=s.name5[i]; d=s.dress; o=s.look(int(s.real[i])); return d(o[0]),o[1],int(n)
def workb(c,n,names,seed):
    w=[Body(names,seed+i) for i in range(n)]
    while True:
        T=c.recv()
        if T is None: return
        M,E,A,D,N=np.empty((T,n,5),int),np.empty((T,n,64,64,3),np.uint8),np.empty((T,n,10,64),np.uint8),np.empty((T,n),int),np.empty((T,n),int)
        for t in range(T):
            for i,x in enumerate(w): M[t,i]=x.name5; E[t,i],A[t,i],D[t,i]=x.move(x.now); x.next(); N[t,i]=x.name5[x.now]      # after a change of world the new body's own next movement
        c.send((E,A,D,N,M))
class ManyBodies(Many):
    def __init__(s,n,names,seed,procs=16):
        s.cut=[len(x) for x in np.array_split(np.arange(n),procs)]; s.c=[]; at=0
        for k in s.cut: a,b=mp.Pipe(); mp.Process(target=workb,args=(b,k,names,seed*1000+at),daemon=True).start(); s.c.append(a); at+=k
def one(x):
    names,seed,warm=x; g=np.random.default_rng(seed)
    while True:
        w=Body([names[g.integers(len(names))]],int(g.integers(1<<30)),True); w.left=10**9; w.rest=.1; E,A,D=[],[],[]
        for _ in range(warm): e,a,d=w.move(w.now); E.append(e); A.append(a); D.append(d); w.next()
        for _ in range(4):
            i,j=g.choice(5,2,replace=False); 
            if min(D.count(int(w.name5[i])),D.count(int(w.name5[j])))<6: continue      # both movements have been tried
            st=w.ale.cloneState(include_rng=True); tail=w.tail.copy(); x_=w.move(i)[0]; w.ale.restoreState(st); w.tail=tail; y_=w.move(j)[0]; w.ale.restoreState(st)
            if (np.abs(x_.astype(int)-y_).max(2)>40).sum()>=6: return np.stack(E),np.stack(A),np.array(D),int(w.name5[i]),int(w.name5[j]),x_,y_,w.name
def moments(names,seed,n,warm=240,procs=8):
    """the exam: a world with a body of five movements under names drawn anew, warm looks of trying, then two of them from the very same moment"""
    with mp.Pool(procs) as p: return p.map(one,[(names,seed*100000+i,warm) for i in range(n)],chunksize=4)
def habit(X,last):
    """the price: no mind, only this.  For each of the two movements the mean change it brought during the stay; the pairing that fits better.  Blurred a little, seen where things are now is not known to it."""
    ok=[]
    for E,A,D,x,y,fx,fy,_ in X:
        E=E[-last:].astype(np.float32); D=D[-last:]; ch=E[1:]-E[:-1]; m=[ch[D[1:]==k].mean(0) if (D[1:]==k).any() else np.zeros(E.shape[1:],np.float32) for k in (x,y)]; a,b=fx-E[-1],fy-E[-1]; s=((m[0]-m[1])*(a-b)).sum(); ok.append(.5 if s==0 else float(s>0))
    return float(np.mean(ok))
if __name__=='__main__':
    import pickle, time, os; t=time.time(); D='D:/ATANOR-experiments/world-first/out/'; X=moments(KEPT,91,600); print('never lived',len(X),'%.0f s'%(time.time()-t),flush=True); Y=moments(lived(),92,300); pickle.dump((X,Y),open(D+'bodies.pkl','wb')); print('plain habit, never lived:',{k:round(habit(X,k),3) for k in (4,30,120,240)},'lived',{k:round(habit(Y,k),3) for k in (4,30,120,240)},'%.0f s'%(time.time()-t),flush=True)
    v=ManyBodies(64,lived(),1); v.stretch(40); t=time.time(); [v.stretch(40) for _ in range(4)]; print('stretches a second %.1f'%(4/(time.time()-t)))
