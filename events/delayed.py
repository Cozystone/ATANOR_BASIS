"""Frozen forecasts. Oracle labels live only in generator and scoring functions."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numba import njit
from scipy.stats import rankdata
from synapse import Synapse

T = 4096
AGES = (16,64)
NAMES = ('pulse','no_alarm','calendar','pooled','TD1','change','timeout','oracle')


def world(kind,seed):
    r = np.random.default_rng([seed,('steady','changes','tail').index(kind)])
    curves = []
    for channel in range(6):
        pars = []
        while len(pars)<T:
            p = r.uniform(.15,.98)
            mix = r.uniform(.1,.9)
            short = np.exp(r.uniform(np.log(2),np.log(24)))
            long = np.exp(r.uniform(np.log(128 if kind=='tail' else 25),
                                    np.log(1536 if kind=='tail' else 112)))
            length = int(r.integers(350,950)) if kind=='changes' else T
            pars.extend([(p,mix,short,long)]*length)
        p,m,a,b = np.array(pars[:T]).T
        d = r.geometric(1/np.where(r.random(T)<m,a,b))
        d[r.random(T)>p] = 0
        F = np.stack([1-m*(1-1/a)**t-(1-m)*(1-1/b)**t for t in AGES],axis=1)
        curves.append((d,p,F,r.random(T)))
    return curves


def deliver(d):
    receipts=[[] for _ in range(T)]
    for i,delay in enumerate(d):
        if delay and i+delay<T:
            receipts[i+delay].append(i)
    return receipts


@njit(cache=True)
def controls(matured):
    # TD(1) terminal one-hot return, and top-16 Bayesian change filter
    # on exactly the same observed delay bins. No true switch inputs.
    out=np.zeros((T,2,2))
    td=np.full(4,.25)
    counts=np.full((17,4),.5)
    weight=np.zeros(17)
    weight[0]=1.
    for t in range(T):
        j=matured[t]
        if j>=0:
            td*=1.-1./512
            td[j]+=1./512
            counts[16,:]=.5
            weight[:16]*=.998
            weight[16]=.002
            for h in range(17):
                weight[h]*=counts[h,j]/counts[h].sum()
                counts[h,j]+=1
            worst=np.argmin(weight)
            weight[worst]=weight[16]
            counts[worst]=counts[16]
            weight[16]=0.
            weight/=weight.sum()
        mix=np.zeros(4)
        for h in range(16):
            mix+=weight[h]*counts[h]/counts[h].sum()
        for k in range(2):
            out[t,0,k]=td[3]/td[k+1:].sum()
            out[t,1,k]=mix[3]/mix[k+1:].sum()
    return out


def channel(receipts,u):
    s=Synapse()
    matured=np.full(T,-1,np.int64)
    bins={}
    rows=[]
    pooled=[]
    for t,origins in enumerate(receipts):
        s.advance(t)
        for o in origins:
            s.receive(o)
            lag=t-o
            if lag<=256:
                bins[o]=int(lag>16)+int(lag>64)
        if t>=256:
            matured[t]=bins.pop(t-256,3)
        pooled.append((s.yes,s.start,s.arrived))
        rows.append(s.issue(u[t]))
    assert abs(s.no+s.yes+sum(np.exp((i-s.time)/s.tau) for i in s.pending)-s.start)<1.e-7
    return np.array(rows),np.array(pooled),controls(matured)


def metrics(y,p):
    n=y.sum()
    m=len(y)-n
    auc=(rankdata(p)[y].sum()-n*(n+1)/2)/(n*m)
    return dict(brier=float(np.mean((p-y)**2)),auc=float(auc),
                recall=float(np.mean(p[y]>=.5)),false_late=float(np.mean(p[~y]>=.5)))


def run(job):
    kind,seed=job
    data=world(kind,seed)
    output=[channel(deliver(d),u) for d,_,_,u in data]
    A,H,C=[np.stack(z) for z in zip(*output)]
    d,p,F=[np.stack(z) for z in list(zip(*data))[:3]]
    late=np.broadcast_to(np.arange(T)>=T//2,d.shape)
    pred=A[:,:,0]
    result=dict(kind=kind,seed=seed,ages={})
    for key,mask in [('early',np.broadcast_to(np.arange(T)<256,d.shape)),('late',late)]:
        result[key]=dict(p_mae=float(abs(pred-p)[mask].mean()),
                         cdf_mae=float(abs(A[:,:,3:5]-F)[mask].mean()))
    result['premature']=float((A[:,:,5]<=d)[late & (d>0)].mean())
    for k,t in enumerate(AGES):
        valid=late & ((d==0)|(d>t))
        y=(d==0)[valid]
        f=A[:,:,3+k]
        def silent(q,g):
            return (1-q)/(1-q*g)
        poolp=(2+H[:,:,0].sum(0))/(4+H[:,:,1].sum(0))
        poolf=((H[:,:,2]+2)*f).sum(0)/(H[:,:,2]+2).sum(0)
        guesses=[silent(A[:,:,j],f) for j in range(3)]
        guesses.extend([np.broadcast_to(silent(poolp,poolf),d.shape),
                       C[:,:,0,k],C[:,:,1,k],np.full(d.shape,float(t>=32)),silent(p,F[:,:,k])])
        result['ages'][t]=dict(n=int(len(y)),missing=int(y.sum()),
            scores={name:metrics(y,a[valid]) for name,a in zip(NAMES,guesses)})
    return result


if __name__=='__main__':
    controls(np.full(T,-1,np.int64))
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(run,[(w,s) for w in ('steady','changes','tail') for s in range(201,207)]))
    Path(__file__).with_name('delayed.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    for w in ('steady','changes','tail'):
        rows=[r for r in results if r['kind']==w]
        for age in AGES:
            print(w,age, np.round([np.mean([r['ages'][age]['scores'][name]['brier'] for r in rows]) for name in NAMES],5))
