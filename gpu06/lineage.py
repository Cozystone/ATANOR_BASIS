"""Development-only lineage engine. No implicit launch or E1 data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROW = np.dtype([('dna','<u4',(32,)),('parent','<i4'),('edit','i1'),
                ('root','<i4'),('loss','<f4'),('gain','<f4')])
NAMES = ('change','split','delete','carry','founder')
GROUP = 512


def save(path,obj):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        if isinstance(obj,np.ndarray):
            np.save(f,obj,allow_pickle=False)
        else:
            f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2).encode())
    os.replace(tmp,path)


def frame(folder,t):
    return folder/f'g{t:06}.npy'


def read(folder,t):
    return np.load(frame(folder,t),mmap_mode='r',allow_pickle=False)


def ancestry(folder,t,i):
    while t>=0:
        row = read(folder,t)[i]
        yield t,i,row
        i=int(row['parent'])
        t-=1


def reproduce(dna,loss,seed,t,synthetic=False):
    from bench import cp,rng
    from dry import breed
    n=len(dna)
    r=rng(701,seed,t)
    tie=cp.asarray(r.integers(2**32,size=n,dtype=np.uint32))
    # Fixture selection order is independent of every phenotype.
    if synthetic:
        key=tie
    else:
        key=(cp.asarray(loss).view(cp.uint32).astype(cp.uint64)<<32)|tie.astype(cp.uint64)
    ranks=cp.argsort(key.reshape(-1,GROUP),axis=1).astype(cp.int64)
    src=cp.asarray(np.ascontiguousarray(dna))
    dst=cp.empty_like(src)
    info=cp.empty((n,2),cp.int32)
    draws=cp.asarray(r.integers(2**32,size=(n,5),dtype=np.uint32))
    breed((n//128,),(128,),(src,ranks,draws,dst,info,np.int32(n)))
    return dst.get(),info.get()


def data(groups,T,rho,seed,stream,index):
    from bench import worlds,rng
    key=int(rng(702,seed,stream,index).integers(2**63))
    return worlds(groups,T,rho,key)


def delta_score(g,w,shuffled):
    # Same observations and marginal target distribution, different order.
    from bench import run,cp
    q,l=run('warp',g,cp.asarray(w))
    _,other=run('warp',g,cp.asarray(shuffled))
    zero=cp.asarray(np.mean(w[:,:,1]**2,axis=1)).repeat(len(g)//len(w))
    return cp.minimum(zero,other)-l


def permute(w,seed,key):
    from bench import rng
    idx=rng(703,seed,key).permuted(np.tile(np.arange(w.shape[1]),(len(w),1)),axis=1)
    return np.take_along_axis(w,idx[:,:,None],axis=1)


def measure(dna,seed,t,groups,T=1024,probe=256):
    from bench import cp,run
    g=cp.asarray(np.ascontiguousarray(dna))
    losses=[]
    for j,rho in enumerate((.2,.8)):
        world=data(groups,T,rho,seed,0,2*t+j)
        state,loss=run('warp',g,cp.asarray(world))
        if not bool(cp.all(cp.isfinite(state))) or float(cp.min(state)) < -1e-5 or float(cp.max(cp.abs(state.sum(1)-1)))>1e-3:
            raise ArithmeticError('Mass or finiteness guard')
        losses.append(loss)
    # Same blind development screen for every founder and every descendant.
    w=data(groups,probe,.65,seed,1,0)
    gain=delta_score(g,w,permute(w,seed,0))
    return ((losses[0]+losses[1])*.5).get(),gain.get()


def version():
    return hashlib.sha256(b''.join((HERE/x).read_bytes() for x in
        ['lineage.py','bench.py','dry.py','core.cu'])).hexdigest()


def admission(folder,t,rows,previous):
    if not np.isfinite(rows['loss']).all() or not np.isfinite(rows['gain']).all():
        raise ArithmeticError('nonfinite')
    if t==0:
        return np.flatnonzero(rows['gain']>0)
    p=rows['parent']
    if np.any(p//GROUP!=np.arange(len(p))//GROUP):
        raise ValueError('cross-population parent')
    changed=(rows['dna']!=previous['dna'][p]).any(1)
    return np.flatnonzero(changed & (rows['gain']>0) & (previous['gain'][p]<=0))


def evolve(folder,groups,count,seed,resume=False):
    from bench import genomes
    n=groups*GROUP
    cfg=dict(groups=groups,count=count,seed=seed,version=version(),numpy=np.__version__,
             lives=[.2,.8],length=1024,screen=.65,screen_length=256)
    if resume:
        if json.loads((folder/'config.json').read_text())!=cfg:
            raise ValueError('different run configuration')
    else:
        folder.mkdir(parents=True,exist_ok=False)
        save(folder/'config.json',cfg)
    first=0
    while frame(folder,first).exists():
        first+=1
    if shutil.disk_usage(folder).free < (count-first)*(ROW.itemsize*n+4096)+2**30:
        raise OSError('Insufficient space for full lineage plus 1 GiB margin')
    last=read(folder,first-1) if first else None
    for t in range(first,count):
        if (folder/'STOP').exists():
            break
        started=time.perf_counter()
        rows=np.zeros(n,ROW)
        if t==0:
            rows['dna']=genomes(n,seed=seed)
            rows['parent']=-1
            rows['root']=np.arange(n)
            rows['edit']=4
        else:
            rows['dna'],info=reproduce(last['dna'],last['loss'],seed,t)
            rows['parent'],rows['edit']=info.T
            rows['root']=last['root'][rows['parent']]
        rows['loss'],rows['gain']=measure(rows['dna'],seed,t,groups)
        hits=admission(folder,t,rows,last)
        save(frame(folder,t),rows)
        save(folder/'progress.json',dict(generation=t,first_hit=int(hits[0]) if len(hits) else None,
            crossings=len(hits),roots=len(np.unique(rows['root'])),seconds=time.perf_counter()-started))
        last=rows
        print(t,len(hits),float(rows['loss'].mean()),flush=True)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path)
    a.add_argument('--groups',type=int,default=128,choices=range(1,129),metavar='1..128')
    a.add_argument('--generations',type=int,default=1000)
    a.add_argument('--seed',type=int,required=True)
    a.add_argument('--resume',action='store_true')
    a.add_argument('--start-evolution',action='store_true',required=True)
    args=a.parse_args()
    if not 1<=args.generations<=999999 or args.seed<0:
        a.error('invalid size or seed')
    evolve(args.folder,args.groups,args.generations,args.seed,args.resume)


if __name__=='__main__':
    main()
