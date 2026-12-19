"""Audit an observed developmental-screen crossing on new paired streams."""
import argparse
import sys
from pathlib import Path
sys.dont_write_bytecode=True
from lineage import (np,read,frame,admission,NAMES,save,data,permute,json,version)


def crossing_batches(folder):
    prev=None
    t=0
    while frame(folder,t).exists():
        rows=read(folder,t)
        ids=admission(folder,t,rows,prev)
        if len(ids):
            yield t,ids
        t+=1
        prev=rows


def describe(dna,j):
    v=int(dna[j])
    if j==28:
        return str(v)
    if j>=24:
        return str(dna.view(np.int16)[2*j:2*j+2].tolist())
    if not v:
        return '-'
    name=([str(x) for x in range(8)]+['x','y','1'])[(v>>6)&15]
    return f'{v&7}->{(v>>3)&7}  {"1-" if v&1024 else ""}{name}  k={v>>11}/32768'


def reverse(parent,child,op):
    """Invert exactly one legal operation, rejecting undocumented side changes."""
    a=parent.copy()
    b=child.copy()
    L=int(a[28])
    changes=np.flatnonzero(a!=b)
    if not len(changes):
        raise ValueError('no effective mutation')
    undo=b.copy()
    redo=a.copy()
    if op==0:
        assert len(changes)==1 and (changes[0]<L or 24<=changes[0]<28)
        j=changes[0]
        undo[j]=a[j]
        redo[j]=b[j]
    elif op==1:
        assert b[28]==L+1 and L<24
        j=np.flatnonzero(a[:L]!=b[:L])[0]
        assert b[j]&2047==b[L]&2047==a[j]&2047
        k=int(a[j])>>11
        undo[j]=int(b[j])+(int(b[L])>>11)*2048
        undo[L]=0
        undo[28]=L
        redo[j]=(int(a[j])&2047)+(k//2)*2048
        redo[L]=(int(a[j])&2047)+((k+1)//2)*2048
        redo[28]=L+1
    elif op==2:
        assert L>1 and b[28]==L-1
        j=changes[0]
        undo[L-1]=b[j] if j<L-1 else a[L-1]
        undo[j]=a[j]
        undo[28]=L
        redo[j]=a[L-1]
        redo[L-1]=0
        redo[28]=L-1
    else:
        raise ValueError('carry')
    if not np.array_equal(undo,a) or not np.array_equal(redo,b):
        raise ValueError('failed genome replay')
    detail=[dict(word=int(i),before=describe(a,i),after=describe(b,i)) for i in changes]
    return undo,redo,detail


def paired(genomes,seed,reps=128,T=512):
    from bench import cp,run
    g=cp.asarray(np.tile(genomes,(reps,1)))
    def score(w):
        return run('warp',g,cp.asarray(w))[1].get().reshape(reps,-1)
    reports=[]
    for j,rho in enumerate((.35,.50,.65)):
        w=data(reps,T,rho,seed,71,j)
        real=score(w)
        mixed=score(permute(w,seed,720+j))
        if not np.array_equal(real[:,:2],real[:,2:]) or not np.array_equal(mixed[:,:2],mixed[:,2:]):
            raise ArithmeticError('replay was not deterministic')
        zero=(w[:,:,1]**2).mean(axis=1)
        ctrl=np.minimum(mixed,zero[:,None])
        dif=ctrl-real
        reports.append(dict(rho=rho,mse=real.mean(0).tolist(),zero=float(zero.mean()),
                        permuted=mixed.mean(0).tolist(),gain=dif.mean(0).tolist(),
                        paired=np.stack([dif[:,0],dif[:,1],real[:,0]-real[:,1]],1).tolist()))
    scores=np.mean([x['paired'] for x in reports],axis=0)
    mean=scores.mean(0)
    se=scores.std(0,ddof=1)/np.sqrt(reps)
    # Descriptive screen only. Many tests and correlated lineages preclude a discovery claim.
    support=bool(mean[0]<=0 and mean[1]>2*se[1] and mean[2]>2*se[2])
    return dict(reps=reps,length=T,worlds=reports,mean=mean.tolist(),se=se.tolist(),
                supported=support)


def audit_one(folder,t,i,seed):
    if t<=0:
        raise ValueError('founders have no parent')
    child=read(folder,t)[i]
    p=int(child['parent'])
    parent=read(folder,t-1)[p]
    undo,redo,detail=reverse(parent['dna'],child['dna'],int(child['edit']))
    dna=np.stack([parent['dna'],child['dna'],undo,redo])
    result=paired(dna,seed)
    result.update(generation=t,index=i,parent=p,mutation=NAMES[child['edit']],
                  changes=detail,seed=seed,genomes=dna.tolist())
    return result


def main():
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path)
    a.add_argument('--seed',type=int,required=True)
    a.add_argument('--at',nargs=2,type=int,metavar=('GEN','ID'))
    a.add_argument('--limit',type=int,default=16)
    args=a.parse_args()
    folder=args.folder
    cfg=json.loads((folder/'config.json').read_text())
    if cfg['version']!=version() or args.seed<0 or args.limit<1:
        a.error('configuration mismatch or invalid arguments')
    def ids():
        for t,indices in crossing_batches(folder):
            if t==0:
                print('Positive founder screens:',len(indices))
                continue
            for i in indices:
                yield t,int(i)
    import itertools
    pairs=[args.at] if args.at else itertools.islice(ids(),args.limit)
    for t,i in pairs:
        path=folder/f'audit-{args.seed}-{t}-{i}.json'
        if path.exists():
            r=json.loads(path.read_text())
        else:
            r=audit_one(folder,t,i,args.seed)
            save(path,r)
        print(t,i,r['mutation'],r['mean'],r['supported'],flush=True)


if __name__=='__main__':
    main()
