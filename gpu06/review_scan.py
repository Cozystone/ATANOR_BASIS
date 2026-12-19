"""Reconcile the accelerated search log and, if empty, document a negative example."""
import json, sys
from lineage import admission
from scan import *


def review(folder,log):
    history=json.loads((OUT/'history.json').read_text())['rows']
    entries=[s.split() for s in log.read_text().splitlines()]
    records={int(t):(int(n),int(e),int(h),float(m)) for t,n,e,h,m in entries}
    limit=max(records)
    assert all(history[t][4]==v[0] for t,v in records.items())
    n=sum(h[4] for h in history[1:limit+1])
    e=sum(v[1] for v in records.values())
    h=sum(v[2] for v in records.values())
    print('last gen, screened, evidence, supported:',limit,n,e,h)
    if h:
        return
    assert limit==999
    assert len(entries)==len(records)
    # Diagnostic only: highest child gain after the two mandatory evidence tests.
    t=max(records,key=lambda j:records[j][-1])
    prev=read(folder,t-1)
    rows=read(folder,t)
    ids=admission(folder,t,rows,prev)
    x=np.stack([prev['dna'][rows['parent'][ids]],rows['dna'][ids]],axis=1)
    a,b=batch(x,SEED,probe_only=True)
    eligible=(a>=2*b-1e-16).all(1)&(a[:,0]>0)
    ids,x=ids[eligible],x[eligible]
    mu,se=batch(x,SEED)
    j=mu[:,1].argmax()
    assert abs(mu[j,1]-records[t][-1])<1e-10
    z=audit_one(folder,t,int(ids[j]),SEED)
    assert not z['supported']
    print(t,int(ids[j]),z['parent'],z['mutation'],z['changes'],z['mean'],z['se'])
    print('probe',z['evidence']['gain'])
    save(folder/('audit-%s-%s-%s.json'%(SEED,t,ids[j])),z)
    m,s=batch(x[j:j+1],CONFIRM,4096)
    print('repeat',m,s)
    save(OUT/'negative.json',dict(diagnostic=z,repeat=dict(seed=CONFIRM,n=4096,mean=m.tolist(),se=s.tolist())))
    save(OUT/'scan.json',dict(screened=n,evidence=e,supported=h,columns=['generation','crossings','prefilter','supported','maximum_gain'],rows=[[j,history[j][4],*records.get(j,(0,0,0,None))[1:]] for j in range(1,1000)]))


if __name__=='__main__':
    review(Path(sys.argv[1]),Path(sys.argv[2]))
