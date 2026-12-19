"""Second diagnostic. Scores on the exact same future observations."""
from audit import np, tags, score, reference, World, GAIN, json, Path

def balanced(X,Y,W,n=8):
    q=np.tanh(np.sqrt(X.shape[1])*(X@W.T))
    z=(q*Y[:,None]).reshape(-1,n,2)
    s0=np.zeros_like(z[:,0]);s1=s0.copy();cross=s0.copy()
    for j in range(n):
        cross+=z[:,j]*((n-2*j)*s0+2*s1)
        s0+=z[:,j];s1+=j*z[:,j]
    cross*=6/(n*(n-1)*(n-2))
    d=GAIN*q[:-1]*q[1:]
    k=np.sum(X[:-1]*X[1:],axis=1)[:,None]
    penalty=Y[:-1,None]**2*d*(2*k+d)
    keep=(np.arange(len(X)-1)+1)%n != 0
    return 2*GAIN*cross.mean(0)-penalty[keep].mean(0)

def run(seed):
    world=World('features',seed)
    stream=world.life()
    X,Y=stream['X'],stream['Y']
    rng=np.random.default_rng([seed,33])
    ends=[0]
    while ends[-1]+3*len(ends)<=len(X):
        ends.append(ends[-1]+3*len(ends))
    js=range(1,len(ends)-2)
    selected=np.array([rng.integers(ends[j-1],ends[j]) for j in js])
    W=tags(X,Y,selected)
    ref=reference(world,W,rng)
    rows=[]
    for j,w,g in zip(js,W,ref):
        start=ends[j+1]; end=start+(ends[j+2]-start)//24*24
        if end==start: continue
        a,b=X[start:end],Y[start:end]
        trip,adj=score(a,b,w)
        rows.append([j,*g,*trip,*adj,*balanced(a,b,w)])
    a=np.array(rows)
    out=[]
    for m in [a[:,2::2]-a[:,1::2],a[:,2::2]]:
        pos=m[:,0]>0
        metrics=[]
        for col in range(1,4):
            pred=m[:,col]
            ok=(pred>0)==pos
            avg=lambda x:np.average(x,weights=a[:,0])
            ba=np.mean([np.average(ok[ix],weights=a[ix,0]) for ix in (pos,~pos)])
            metrics.append([avg(ok),ba,avg(abs(pred-m[:,0])),avg(pred-m[:,0])])
        out.append(metrics)
    return dict(seed=seed,rows=rows,metrics=out)

if __name__=='__main__':
    results=[run(seed) for seed in range(86001,86007)]
    m=np.array([r['metrics'] for r in results])
    print('revision then version; triplet / adjacent / balanced; sign, BA, MAE, deviation')
    print(m.mean(0))
    print(m[:,0,:,0])
    Path('balanced.json').write_text(json.dumps(results,allow_nan=False),encoding='utf8')
