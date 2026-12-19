"""Independent dry generations. Parents are fixed, offspring never re-enter selection."""
import os
import sys
sys.dont_write_bytecode=True
from bench import cp,np,ROOT,worlds,rng,evaluate,stats,timed,genomes,json,audit

breed=cp.RawKernel(r'''
extern "C" __global__ void breed(const unsigned* parents, const long long* rank,
 const unsigned* rnd,unsigned* child,int* lineage,int n){
 int id=blockDim.x*blockIdx.x+threadIdx.x;
 if(id>=n)return;
 int local=id%512, base=id-local;
 int mom=base+(int)rank[base+local%128];
 const unsigned* src=parents+32*mom;
 unsigned* dst=child+32*id;
 for(int j=0;j<32;j++)dst[j]=src[j];
 const unsigned* r=rnd+id*5;
 int L=src[28],op=local<128?3:r[0]%3;
 int j=r[1]%L;
 lineage[id*2]=mom;
 lineage[id*2+1]=op;
 if(op==3)return;
 if(op==2){
    if(L<=1)return;
    dst[j]=src[L-1];dst[L-1]=0;dst[28]=L-1;return;
 }
 if(op==1){
    unsigned k=src[j]>>11;
    if(L>=24||k<=1)return;
    dst[j]=(src[j]&2047)|((k/2)<<11);
    dst[L]=(src[j]&2047)|(((k+1)/2)<<11);
    dst[28]=L+1;return;
 }
 int m=r[1]%(5*L+8);
 int step=(r[2]&1?1:-1)*(1<<(r[3]%15));
 if(m>=5*L){
    short* b=((short*)(dst+24))+m-5*L;
    int val=(int)*b+step;
    if(val>=-32767 && val<=32767)*b=(short)val;
    return;
 }
 j=m/5;
 int v=src[j],a=v&7,b=(v>>3)&7,h=(v>>6)&15,k=v>>11;
 switch(m%5){
 case 0:case 1:{
    int ordinal=r[4]%6, val=0;
    for(;val<8;val++)if(val!=a && val!=b && !ordinal--)break;
    if(m%5==0)a=val;else b=val;
    break;
 }
 case 2:h=(h+1+r[4]%10)%11;break;
 case 3:v^=1024;break;
 case 4:k+=step;break;
 }
 if(k<1||k>32768)return;
 int sum=k;
 for(int u=0;u<L;u++)if(u!=j && (src[u]&7)==a)sum+=src[u]>>11;
 if(sum<=32768)dst[j]=a|(b<<3)|(h<<6)|(v&1024)|(k<<11);
}
''','breed')


def dry(g,seed,inspect):
    n=len(g)
    m=n//512
    r=rng(400,seed)
    data=[worlds(m,1024,rho,seed*2+i) for i,rho in enumerate([.3,.7])]
    ws=[cp.asarray(w) for w in data]
    q,loss=evaluate('warp',g,ws)
    ties=cp.asarray(r.random((m,512),dtype=np.float32))
    # lexicographic order via packed positive FP32 bit pattern and random low bits
    key=(loss.view(cp.uint32).astype(cp.uint64).reshape(m,512)<<32) | (ties*16777216).astype(cp.uint64)
    rank=cp.argsort(key,axis=1).astype(cp.int64)
    child=cp.empty_like(g)
    info=cp.empty((n,2),cp.int32)
    rnd=cp.asarray(r.integers(2**32,size=(n,5),dtype=np.uint32))
    breed((n//128,),(128,),(g,rank,rnd,child,info,np.int32(n)))
    log=info.get()
    if inspect:
        hist=r.permuted(np.arange(1024)[None,:].repeat(m,0),axis=1)
        shuffled=cp.asarray(np.take_along_axis(data[1],hist[:,:,None],axis=1))
        tests=[cp.asarray(worlds(m,128,rho,5000+2*seed+i)) for i,rho in enumerate([.2,.8])]
        audit('warp',g,q,loss,shuffled,tests,cp.asarray(r.integers(1,512,m)))
    return child,log,loss.mean().item()


def verify(child,log,original):
    g=child.get()
    v=g[:,:24]
    mask=np.arange(24)<g[:,28,None]
    assert ((v!=0)==mask).all()
    assert ((v[mask]&7)!=((v[mask]>>3)&7)).all()
    assert (((v>>6)&15)<=10).all()
    assert all((((v>>11)*((v&7)==i)).sum(1)<=32768).all() for i in range(8))
    assert np.array_equal(g[log[:,1]==3],original[log[log[:,1]==3,0]])
    assert (log[:,0]//512==np.arange(len(g))//512).all()


if __name__=='__main__':
    result={}
    for L in (12,24):
        orig=genomes(65536,L)
        g=cp.asarray(orig)
        verify(*dry(g,200,True)[:2],orig)
        item={}
        for mode in (False,True):
            times=[]
            for i in range(11):
                t,(child,log,score)=timed(lambda:dry(g,300+i,mode))
                times.append(t)
            verify(child,log,orig)
            item['with_check' if mode else 'base']=stats(times)
            print(L,mode,np.median(times),flush=True)
        item['pool_bytes']=cp.get_default_memory_pool().total_bytes()
        result[str(L)]=item
    (ROOT/'dry.json').write_text(json.dumps(result,indent=2)+'\n')
