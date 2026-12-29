"""Is the machine built as designed?  Twenty minutes of life with two toys (A on one limb, B on another; every minute the other one is laid on the table), then every gear is stopped once on a copy, the crank is held, the parent turns, ..."""
import numpy as np, sys, copy
from concurrent.futures import ProcessPoolExecutor
from proto1 import *
KW=dict(rho=.01,spark=.02,fly=.2,doubt=.1,leak=.2,gate=.3)
def live(G,toy,lim,T,hold=None,parent=None,cut=None,learn=True,deaf=False,gone=False):
    o=[]
    for t in range(T):
        def world(a):
            d=0. if (hold and hold(t)) else a[lim]
            if parent is not None and t<len(parent): d=parent[t]
            f=toy.turn(0. if gone else d); return f*0 if deaf else f
        x0=G.x.copy(); K0=G.K.copy(); f,p,a,b=G.look(world,cut=cut,learn=learn); o.append(np.r_[np.abs(a),((f-p)**2).sum(),(f**2).sum(),np.abs(G.x-x0).sum(),np.abs(G.K-K0).sum(),a])
    return np.array(o)
def birth(seed):
    r=np.random.default_rng(seed+1000); A,B=Toy(r),Toy(r); la,lb=r.permutation(3)[:2]; G=Gear(seed,**KW); L=G.L
    for i in range(20): o=live(G,*( (A,la) if i%2==0 else (B,lb) ),450)
    res={}
    # 1 stop one gear at a time: how much do the others still move two seconds later (last second), against before
    o=live(G,A,la,450); base=o[-150:,:L].sum(1).mean(); fb=np.sqrt(o[-150:,L+1].mean()); xb=o[-150:,L+2].mean(); kb=o[-150:,L+3].mean()+1e-300; res['before']=(base,fb)
    for name,kw in (('hand held',dict(hold=lambda t:True)),('toy taken away',dict(gone=True)),('ears stopped',dict(deaf=True)),('teeth out',dict(cut='teeth',learn=False)),('inside emptied',dict(cut='inside'))):
        g=copy.deepcopy(G); a=copy.deepcopy(A); g.spark=0.; q=live(g,a,la,30,**kw)[-8:]; res[name]=(q[:,:L].sum(1).mean()/base,np.sqrt(q[:,L+1].mean())/fb,q[:,L+2].mean()/xb)
    # 2 held for a while, then let go: does it know its place?  wrong in the first two seconds of turning on, by the parent at the usual speed (so that every birth is asked the same)
    for m,T in (('10 s',76),('1 min',455),('10 min',4545)):
        g=copy.deepcopy(G); a=copy.deepcopy(A); live(g,a,la,T,hold=lambda t:True); s=np.sign(g.a[la]) or 1.; g.spark=0.
        q=[]
        for t in range(16): g.a[:]=0; g.a[la]=.5; f,p,_,_=g.look(lambda x: a.turn(x[la])); q.append((((f-p)**2).sum(),(f**2).sum()))
        q=np.array(q).sum(0); res['held '+m]=q[0]/q[1]
    # 3 the parent turns one of the two toys, the being's hands at rest: which limb goes along, after half a second to two seconds, and how fast against the parent
    ok=[];sp=[]
    for toy,lim in ((A,la),(B,lb)):
        for v in (.25,.5,.8,-.5):
            g=copy.deepcopy(G); a=copy.deepcopy(toy); g.a[:]=0; q=live(g,a,lim,15,parent=np.full(15,v)); m=q[4:,-L:].mean(0); ok.append(np.argmax(np.abs(m))==lim); sp.append(m[lim]/v)
    res['right limb']=np.mean(ok); res['its speed against the parent']=np.median(sp)
    # 4 the parent lets go after two seconds: does the right limb go on turning it by itself for the next minute
    go=[]
    for toy,lim in ((A,la),(B,lb)):
        g=copy.deepcopy(G); a=copy.deepcopy(toy); g.a[:]=0; live(g,a,lim,15,parent=np.full(15,.5)); q=live(g,a,lim,450); go.append(q[:,:L].mean(0)[lim]/q[:,:L].mean(0).sum())
    res['goes on: share of right limb']=np.mean(go)
    # 5 other speeds
    for v in (.1,.5,1.,2.,-.5):
        g=copy.deepcopy(G); a=copy.deepcopy(A); g.spark=0.; q=[]
        for t in range(60): g.a[:]=0; g.a[la]=v; f,p,_,_=g.look(lambda x: a.turn(x[la]),learn=False); q.append((((f-p)**2).sum(),(f**2).sum()))
        q=np.array(q)[20:].sum(0); res[f'wrong at speed {v}']=q[0]/q[1]
    return res
if __name__=='__main__':
    B=int(sys.argv[1])
    with ProcessPoolExecutor(24) as ex: R=list(ex.map(birth,range(1,B+1)))
    for k in R[0]:
        z=np.array([np.atleast_1d(q[k]) for q in R],float); print(f'{k:32s} median {np.round(np.median(z,0),4)}  mean {np.round(z.mean(0),4)}  worst {np.round(z.max(0),3)} least {np.round(z.min(0),3)}')
