"""Exact minimum edit distance 1/2 on digital 06 genomes, no reproduction."""
import sys
sys.dont_write_bytecode=True
import struct,hashlib
from bench import np,cp,ROOT,json,run,kernels
from lineage import data,save
OUT=ROOT/'handoff'
steps=[s*(1<<k) for k in range(15) for s in (-1,1)]
def edits(g):
    L=g[112]
    for i in range(96,112,2):
        a=struct.unpack_from('<h',g,i)[0]
        for s in steps:
            if abs(a+s)<=32767:
                yield g[:i]+struct.pack('<h',a+s)+g[i+2:]
    words=struct.unpack_from('<24I',g)
    for j,v in enumerate(words[:L]):
        a,b,h,k=v&7,v>>3&7,v>>6&15,v>>11
        def update(u):
            return g[:4*j]+struct.pack('<I',u)+g[4*j+4:]
        if L>1:
            yield update(words[L-1])[:4*(L-1)]+bytes(4)+g[4*L:112]+bytes([L-1])+g[113:]
        if k>1 and L<24:
            yield update((v&2047)+((k//2)<<11))[:4*L]+struct.pack('<I',(v&2047)+(((k+1)//2)<<11))+g[4*L+4:112]+bytes([L+1])+g[113:]
        def room(src):
            return 32768-sum(u>>11 for i,u in enumerate(words[:L]) if i!=j and u&7==src)
        for d in range(8):
            if d not in (a,b):
                if k<=room(d): yield update(v-a+d)
                yield update(v+8*(d-b))
        for d in range(11):
            if d!=h: yield update(v+64*(d-h))
        yield update(v^1024)
        limit=room(a)
        for s in steps:
            if 1<=k+s<=limit: yield update(v+2048*s)

def evaluate(gs):
    g=cp.asarray(np.frombuffer(b''.join(gs),'<u4').reshape(-1,32))
    scores=[]
    for rep in range(4):
        parts=[[],[]]
        for j,rho in enumerate((.2,.8)):
            x,y=data(1,1024,rho,80301,rep,j)[0].T
            u=data(1,1024,rho,80302,rep,j).prod(2)[0]
            for mode,target in enumerate([y,.2*x+.4*u+.4*y]):
                for s in (-1,1):
                    for t in ((-1,1) if not mode else (s,)):
                        w=cp.asarray(np.stack([s*x,t*target],1)[None].copy())
                        parts[mode].append(run('warp',g,w)[1].get().astype(float))
        scores.append([np.mean(z,0) for z in parts])
    return np.array(scores)

def main():
    code=(ROOT/'core.cu').read_text().replace('err+=(y-xy.y)*(y-xy.y);','err+=y*(2*xy.y-y);')
    kernels['warp']=cp.RawKernel(code,'warp')
    rows=[]
    for a in json.loads((OUT/'representatives.json').read_text())['representatives']:
        if a['generation']!=999: continue
        g=bytes.fromhex(a['hex'])
        assert hashlib.sha256(g).hexdigest()==a['sha256']
        one=sorted(set(edits(g))-{g})
        prev={}
        for i,p in enumerate(one):
            for v in edits(p): prev.setdefault(v,i)
        two=sorted(prev.keys()-set(one)-{g})
        gs=[g]+one+two
        z=evaluate(gs)
        assert np.isfinite(z).all()
        mean=z.mean(0)
        for depth,lo,hi in [(1,1,len(one)+1),(2,len(one)+1,len(gs))]:
            for mode in (0,1):
                m=mean[mode,lo:hi]
                best=lo+int(m.argmax())
                wins=(z[:,mode,lo:hi]>0).all(0)
                parents=np.array([0]*len(one) if depth==1 else [prev[v]+1 for v in two])
                path=np.zeros(len(m),bool)
                if depth==2:
                    for i,p in enumerate(one):
                        if mean[mode,i+1]>mean[mode,0]:
                            for v in edits(p):
                                if v in lookup and mean[mode,lookup[v]+lo]>mean[mode,i+1]: path[lookup[v]]=True
                else: lookup={v:i for i,v in enumerate(two)}
                row=dict(group=a['group'],depth=depth,world=mode,total=len(m),positive=int((m>0).sum()),consistent=int(wins.sum()),above_1e6=int((m>1e-6).sum()),uphill=int((path&wins).sum()),best=float(m.max()),root=float(mean[mode,0]),via=gs[parents[best-lo]].hex(),dna=gs[best].hex())
                rows.append(row)
                print(*list(row.values())[:9],flush=True)
    save(OUT/'neighbors.json',rows)
if __name__=='__main__': main()
