"""06 throughput only. No generations, mutations or E1 holdout data."""
import json, time
from pathlib import Path
import numpy as np
import cupy as cp

ROOT = Path(__file__).resolve().parent
clock = time.perf_counter
sync = cp.cuda.Stream.null.synchronize
mod = cp.RawModule(code=(ROOT/'core.cu').read_text(), options=('--std=c++17',))
kernels = {k: mod.get_function(k) for k in ('warp','scalar')}


def rng(*keys):
    return np.random.Generator(np.random.Philox([606, *keys]))


def genomes(n, length=12, seed=None):
    r = rng(0,n,length) if seed is None else rng(700,seed,n,length)
    a = r.integers(8,size=(n,length),dtype=np.uint32)
    b = (a+r.integers(1,8,size=a.shape,dtype=np.uint32))%8
    g = np.zeros((n,32),np.uint32)
    g[:,:length] = (a + 8*b + 64*r.integers(11,size=a.shape)
                    + 1024*r.integers(2,size=a.shape) + ((2048 if length==12 else 1024)<<11))
    g.view(np.int16)[:,48:56] = r.integers(-32767,32768,size=(n,8))
    g[:,28] = length
    return g


def worlds(groups,T,rho,key):
    r = rng(1,key)
    size = (groups,T)
    change = r.random(size)<.125
    change[:,0]=True
    pos = np.maximum.accumulate(change*np.arange(T),axis=1)
    theta = np.take_along_axis(r.uniform(-1,1,size),pos,1)
    x = r.choice([-1.,1.],size=size)
    y = x*np.where(r.random(size)<rho,theta,r.uniform(-1,1,size))
    return np.stack([x,y],-1).astype('f')


def run(layout,g,world,q=None):
    n = len(g)
    T = world.shape[1]
    assert n%len(world)==0 and world.flags.c_contiguous
    if q is None:
        q = cp.full((n,8),.125,'f')
    assert q.flags.c_contiguous and q.shape==(n,8)
    loss = cp.zeros(n,'f')
    data = g if layout=='warp' else cp.ascontiguousarray(g.T)
    threads = n*(32 if layout=='warp' else 1)
    for t in range(0,T,128):
        args = tuple(map(np.int32,[n,n//len(world),T,t,min(T,t+128)]))
        kernels[layout](((threads+127)//128,),(128,),(data,world,q,loss,*args))
    return q,loss/T


def reference(g,world):
    q = np.full((len(g),8),.125)
    w = g.view(np.int16)[:,48:56].astype(float)/32767
    err = np.zeros(len(g))
    rows = np.arange(len(g))[:,None]
    v = g[:,:24]
    a,b,h = v&7,(v>>3)&7,(v>>6)&15
    for x,y in world[0].astype(float):
        for p,val in ((8,x),(9,y)):
            u = np.where(h<8,q[rows,h&7],np.where(h==10,1,(1+val)/2))
            u = np.where((v&1024)!=0,1-u,u)
            f = (v>>11)/32768*q[rows,a]*u*((h<8)|(h==10)|(h==p))
            np.add.at(q,(rows,a),-f)
            np.add.at(q,(rows,b),f)
            if p==8:
                err += ((q*w).sum(1)-y)**2
    return q,err/world.shape[1]


def check():
    g = np.vstack([genomes(32),genomes(32,24)])
    w = worlds(1,1024,.7,99)
    q,l = reference(g,w)
    result={}
    for k in kernels:
        state,loss = run(k,cp.asarray(g),cp.asarray(w))
        s = state.get()
        dq,dl = abs(q-s).max(),abs(l-loss.get()).max()
        assert max(dq,dl)<.0001 and s.min()>=-1e-6,(dq,dl)
        result[k]=dict(state=float(dq),mse=float(dl))
    return result


def evaluate(k,g,ws):
    _,lo=run(k,g,ws[0])
    q,hi=run(k,g,ws[1])
    return q,(lo+hi)*.5


def audit(k,g,q,loss,shuffled,tests,random_ids):
    # One best and one uniformly drawn different individual per group.
    best=loss.reshape(-1,512).argmin(1)
    idx=cp.stack((best,(best+random_ids)%512),axis=1)
    ids=(idx+512*cp.arange(len(best))[:,None]).ravel()
    picked=cp.ascontiguousarray(g[ids])
    scrambled,_=run(k,picked,shuffled)
    start=cp.stack([q[ids],cp.full_like(scrambled,.125),scrambled],axis=1)
    batch=cp.repeat(picked,3,axis=0)
    metrics=[]
    for w in tests:
        _,m=run(k,batch,w,start.reshape(-1,8).copy())
        metrics.append(m.reshape(-1,3).mean(0))
    return cp.stack(metrics).get().tolist()


def stats(ms):
    return dict(median=float(np.median(ms)),p95=float(np.percentile(ms,95)),samples=ms)


def timed(f):
    sync()
    t=clock()
    result=f()
    sync()
    return (clock()-t)*1000,result


def prepare(n):
    m=n//512
    g=cp.asarray(genomes(n))
    lo,hi=[worlds(m,1024,r,i) for i,r in enumerate([.3,.7])]
    scrambled=np.take_along_axis(hi,rng(2).permuted(np.tile(np.arange(1024),(m,1)),axis=1)[:,:,None],axis=1)
    tests=[cp.asarray(worlds(m,128,r,10+i)) for i,r in enumerate([.2,.8])]
    return g,[cp.asarray(lo),cp.asarray(hi)],cp.asarray(scrambled),tests,cp.asarray(rng(3).integers(1,512,m))


def bench(n):
    setup,(g,ws,shuf,tests,ids)=timed(lambda:prepare(n))
    res=dict(n=n,setup=setup)
    for k in kernels:
        def step():
            return evaluate(k,g,ws)
        q,l=step()
        def inspect():
            return audit(k,g,q,l,shuf,tests,ids)
        inspect()
        sync()
        times,checks=[],[]
        for _ in range(11):
            a,(q,l)=timed(step)
            b,summary=timed(inspect)
            times.append(a)
            checks.append(b)
        mass=float(cp.abs(q.sum(1)-1).max())
        minimum=float(q.min())
        assert mass<1e-4 and minimum>=-1e-6 and bool(cp.isfinite(l).all()),(mass,minimum)
        rate=n*1000/np.median(times)
        res[k]=dict(eval_ms=stats(times),audit_ms=stats(checks),per_s=float(rate),
                    mass=mass,minimum=minimum,loss=float(l.mean()),audit_summary=summary)
        print(n,k,round(rate),round(np.median(times),3),round(np.median(checks),3),flush=True)
    assert abs(res['warp']['loss']-res['scalar']['loss'])<1e-5
    res['pool_bytes']=cp.get_default_memory_pool().total_bytes()
    return res


if __name__=='__main__':
    device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    report=dict(gpu=device,cupy=cp.__version__,numpy=np.__version__,
                driver=cp.cuda.runtime.driverGetVersion(),check=check(),rows=[])
    print(device,report['check'],flush=True)
    for n in [4096,16384,65536]:
        cp.get_default_memory_pool().free_all_blocks()
        report['rows'].append(bench(n))
    (ROOT/'measurements.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
