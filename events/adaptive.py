"""Last public development comparison. Retain the fixed evaluation stream."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from delayed import world, deliver, Synapse, T, AGES, metrics

def track(receipts,u):
    slow,fast=Synapse(512),Synapse(48)
    rows=[]
    for t,origins in enumerate(receipts):
        for clock in (slow,fast):
            clock.advance(t)
            for origin in origins:
                clock.receive(origin)
        a,b=slow.issue(u[t]),fast.issue(u[t])
        # Joint bins of recent receipt intensity; no nonarrival labels.
        def bins(s):
            return np.array([s[3],s[4]-s[3],1.-s[4]])*s[2]
        l,r=bins(a),bins(b)
        shift=np.sum((r-l)**2/(.02+l))
        mix=max(0.,1.-.035/max(1.e-12,shift))
        rows.append([*a[:5],*b[:5],mix])
    return np.array(rows)

def recall10(y,q):
    # Offline ranking diagnostic only. Reject whole tied groups at cutoff.
    neg=np.sort(q[~y])
    limit=neg[int(np.ceil(.90*len(neg)))-1]
    return float((q[y]>limit).mean())

def compare(job):
    kind,seed=job
    data=world(kind,seed)
    a=np.stack([track(deliver(d),u) for d,_,_,u in data])
    d,p,F=[np.stack(z) for z in list(zip(*data))[:3]]
    late=np.broadcast_to(np.arange(T)>=T//2,d.shape)
    mix=a[:,:,10]
    result=dict(kind=kind,seed=seed,ages={})
    for k,t in enumerate(AGES):
        valid=late & ((d==0)|(d>t))
        y=(d==0)[valid]
        scores={}
        def score(name,prob,mass):
            q=((1-prob)/(1-mass))[valid]
            assert np.isfinite(q).all() and q.min()>=0 and q.max()<=1
            scores[name]=dict(**metrics(y,q),recall10=recall10(y,q),
                p_mae=float(abs(prob-p)[late].mean()),cdf_mae=float(abs(mass/prob-F[:,:,k])[late].mean()))
        score('oracle',p,p*F[:,:,k])
        for name,j in [('pulse',0),('calendar',2)]:
            slow,fast=a[:,:,j],a[:,:,5+j]
            left,right=slow*a[:,:,3+k],fast*a[:,:,8+k]
            score(name,slow,left)
            score('adaptive_'+name,(1.-mix)*slow+mix*fast,(1.-mix)*left+mix*right)
        result['ages'][t]=scores
    return result

if __name__=='__main__':
    baseline=json.loads(Path(__file__).with_name('delayed.json').read_text())
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(compare,[(r['kind'],r['seed']) for r in baseline]))
    for a,b in zip(rows,baseline):
        for t in AGES:
            for key in ['pulse','calendar','oracle']:
                assert abs(a['ages'][t][key]['brier']-b['ages'][str(t)]['scores'][key]['brier'])<1.e-10
    Path(__file__).with_name('adaptive.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    for w in ('steady','changes','tail'):
        for t in AGES:
            group=[a['ages'][t] for a in rows if a['kind']==w]
            print(w,t,'brier auc recall false_late recall10 p_mae cdf_mae')
            for key in group[0]:
                print(key,np.round(np.mean([list(a[key].values()) for a in group],0),4))
