import sys
sys.dont_write_bytecode=True
from neighbors import *
rows=json.loads((OUT/'neighbors.json').read_text())
found=[]
for depth in (1,2):
    print(depth,sum(r['total'] for r in rows if not r['world'] and r['depth']==depth))
for a in json.loads((OUT/'representatives.json').read_text())['representatives']:
    if a['generation']!=999 or not any(r['positive'] and r['group']==a['group'] for r in rows): continue
    g=bytes.fromhex(a['hex'])
    one=set(edits(g))-{g}
    two=sorted({v for p in one for v in edits(p)}-one-{g})
    code=(ROOT/'core.cu').read_text().replace('err+=(y-xy.y)*(y-xy.y);','err+=y*(2*xy.y-y);')
    kernels['warp']=cp.RawKernel(code,'warp')
    for mode,m in enumerate(evaluate(two).mean(0)):
        found.extend([(mode,two[i]) for i in np.where(m>0)[0]])
s=np.zeros(32,'<u4')
s[:2]=[(32768<<11)+512+8,(32768<<11)+512+1024+1]
s[28]=2
s.view('<i2')[48:50]=[-26214,26214]
result=[]
for mode in (0,1):
    dna=[v for k,v in found if k==mode]+[s.tobytes()]
    n=1024
    gs=cp.asarray(np.frombuffer(b''.join(dna)*n,'<u4').reshape(-1,32))
    vals=[]
    for j,rho in enumerate((.2,.8)):
        w=data(n,1024,rho,80311,mode,j)
        if mode: w[:,:,1]=.2*w[:,:,0]+.4*data(n,1024,rho,80312,mode,j).prod(2)+.4*w[:,:,1]
        vals.append(run('warp',gs,cp.asarray(w))[1].get().astype(float).reshape(n,-1))
    z=np.mean(vals,0)
    m=z.mean(0)
    se=z.std(0,ddof=1)/np.sqrt(n)
    print(mode,len(m)-1,(m[:-1]>0).sum(),(m[:-1]>3*se[:-1]).sum(),m[:-1].max(),m[-1],se[-1])
    for v,b,e in zip(dna,m,se):
        result.append(dict(world=mode,control=v==s.tobytes(),dna=v.hex(),gain=b,se=e))
save(OUT/'neighbor_check.json',result)
