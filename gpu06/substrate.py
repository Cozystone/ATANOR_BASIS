"""Paired substrate comparison only. E1 seal excluded. Never runs a factorial."""
import sys
sys.dont_write_bytecode=True
from lineage import read,data,save,reproduce,version,Path,np,json
from bench import cp,run,kernels,ROOT,genomes
OUT=ROOT/'handoff'
seed=20261220
flow=kernels['warp']
src=(ROOT/'core.cu').read_text()
start=src.index('            float f=',src.index('void warp'))
end=src.index('            if(p==8)',start)
signed=cp.RawKernel(src[:start]+"""
            int h=(v>>6)&15;
            float a=SH(q,v&7),b=SH(q,h&7);
            float signal=h==10?1.f:(h<8?a*b:(h==p?a*(p==8?xy.x:xy.y):0.f));
            float f=(v>>11)*(1.f/32768)*signal*((v&1024)?-1.f:1.f);
            q*=.875f;
            #pragma unroll
            for(int j=0;j<24;j++){
                float z=SH(f,j);
                if(in&(1u<<j))q+=z;
            }
            q=fminf(1.f,fmaxf(-1.f,q));
"""+src[end:],'warp')

def score(g,worlds):
    d=cp.asarray(np.ascontiguousarray(g))
    loss=sum(run('warp',d,cp.asarray(w))[1] for w in worlds)*.5
    assert bool(cp.isfinite(loss).all())
    return loss.get()

def main(folder):
    cfg=json.loads((folder/'config.json').read_text())
    assert cfg['version']==version() and cfg['seed']==seed
    g=genomes(65536,seed=seed)
    assert np.array_equal(g,read(folder,0)['dna'])
    kernels['warp']=signed
    history=[]
    for t in range(1000):
        if t:
            old=g
            g,info=reproduce(g,l,seed,t)
            assert (info[:,0]//512==np.arange(len(g))//512).all()
            changed=(g!=old[info[:,0]]).any(1).reshape(128,512)[:,128:].mean()
        w=[data(128,1024,r,seed,0,2*t+j) for j,r in enumerate((.2,.8))]
        l=score(g,w)
        if t in (0,999):
            kernels['warp']=flow
            a=read(folder,t)
            assert np.array_equal(score(a['dna'],w),a['loss'])
            kernels['warp']=signed
        best=np.argmin(l.reshape(128,512),1)+np.arange(128)*512
        history.append([t,float(l.mean()),float(l[best].mean()),float(changed) if t else 0,float(g[:,28].mean())])
        if t%100==0 or t==999: print(history[-1],flush=True)
        if t in (0,999): save(OUT/f'signed{t}.json',[v.tobytes().hex() for v in g[best]])
    save(OUT/'signed_curve.json',history)
if __name__=='__main__': main(Path(sys.argv[1]))
