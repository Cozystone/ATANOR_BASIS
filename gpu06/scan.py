"""Batch the existing revert.py developmental test, retaining chronological ties."""
import sys
sys.dont_write_bytecode=True
from revert import crossing_batches,reverse,audit_one,save,read,Path,np,data,permute
from bench import cp,run,rng

SEED=20261221
CONFIRM=20261222
OUT=Path(__file__).resolve().parent/'handoff'


def batch(x,seed,n=128,probe_only=False):
    # x = [candidate, parent/child, 32]. Reverse/redo equality checked separately.
    g=cp.asarray(np.tile(x.reshape(-1,32),(n,1)))
    def score(w):
        return run('warp',g,cp.asarray(w))[1].get().reshape(n,len(x),2)
    pairs=[]
    for j,rho in ([] if probe_only else enumerate((.35,.5,.65))):
        w=data(n,512,rho,seed,71,j)
        l=score(w)
        gain=np.minimum(score(permute(w,seed,720+j)),(w[:,:,1]**2).mean(1)[:,None,None])-l
        pairs.append(np.stack([gain[:,:,0],gain[:,:,1],l[:,:,0]-l[:,:,1]],-1))
    if not probe_only: p=np.mean(np.asarray(pairs,dtype=float),0)
    r=rng(705,seed)
    signs=r.choice([-1.,1.],(n,2))
    theta=r.uniform(-1,1,n)
    target=(signs[:,1]*theta)[:,None,None]
    def pred(s):
        w=np.empty((n,2,2),'f')
        w[:,:,0]=signs
        w[:,0,1]=s*signs[:,0]*theta
        w[:,1,1]=-1
        lo=score(w)
        w[:,1,1]=1
        return (lo-score(w))*.5
    eff=((pred(-1)-target)**2-(pred(1)-target)**2)*.5
    effect=np.concatenate([eff[:,:,1:],eff[:,:,1:]-eff[:,:,:1]],2)
    p=effect if probe_only else np.concatenate([p,effect],2)
    mu=p.mean(0)
    se=p.std(0,ddof=1)/np.sqrt(n)
    return mu,se


def scan(folder):
    counts=[]
    for t,ids in crossing_batches(folder):
        if not t:
            continue
        current=read(folder,t)[ids]
        parents=read(folder,t-1)[current['parent']]
        x=np.stack([parents['dna'],current['dna']],axis=1)
        for k in range(len(x)):
            reverse(*x[k],current[k]['edit'])
        # The last two required tests depend on just two observations.
        # Run them first, using identical FP64 reductions. Keep borderline cases.
        early,noise=batch(x,SEED,probe_only=True)
        eligible=(early>=2*noise-1e-16).all(1) & (early[:,0]>0)
        total=len(ids)
        if not eligible.any():
            counts.append([int(t),total,0])
            continue
        ids,x=ids[eligible],x[eligible]
        mu,se=batch(x,SEED)
        keep=(mu[:,0]<=0)&(mu[:,1:]>2*se[:,1:]).all(1)
        print(t,total,len(ids),keep.sum(),mu[:,1].max(),flush=True)
        counts.append([int(t),total,int(keep.sum())])
        if keep.any():
            results=[]
            for i in ids[keep]:
                r=audit_one(folder,t,int(i),SEED)
                assert r['supported']
                results.append(r)
            save(OUT/'first.json',dict(seed=SEED,checked=counts,hits=results))
            # Independent robustness check, all first-generation ties, no reselection.
            summary=[]
            for z in x[keep]:
                m,s=batch(z[None],CONFIRM,4096)
                summary.append(dict(mean=m[0].tolist(),se=s[0].tolist()))
            save(OUT/'repeat.json',dict(seed=CONFIRM,n=4096,results=summary))
            return


if __name__=='__main__':
    scan(Path(sys.argv[1]))
