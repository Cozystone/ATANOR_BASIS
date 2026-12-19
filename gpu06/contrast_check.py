"""Unsealed checks, paired gains in float32 before averaging in float64."""
import sys
sys.dont_write_bytecode=True
from retention import *
from lineage import permute
def get(name): return json.loads((OUT/(name+'.json')).read_text())
def check(hexes,s,ret=False):
    dna=np.frombuffer(b''.join(bytes.fromhex(h) for h in hexes),'<u4').reshape(-1,32)
    n=512
    g=cp.asarray(np.tile(dna,(n,1)))
    gains=[]
    for j,r in enumerate((.2,.8)):
        w=worlds(n,55,77101)[j] if ret else data(n,1024,r,77103,0,j)
        sh=permute(w,77104,j)
        ref=.2*w[:,:,0] if ret else 0.
        base=np.mean((w[:,:,1].astype(float)-ref)**2,1)
        code=src
        if s: code=signed.code if hasattr(signed,'code') else code
        kernels['warp']=signed if s else flow
        l,h=[run('warp',g,cp.asarray(np.ascontiguousarray(v)))[1].get().astype(float).reshape(n,-1) for v in (w,sh)]
        gains.append(np.stack([l,base[:,None]-l,h-l],2))
    z=np.array(gains)
    avg=z.mean(0)
    m=avg.mean(0)
    se=avg.std(0,ddof=1)/np.sqrt(n)
    ok=(m[:,1:]>3*se[:,1:]).all(1)
    print('mean',m.mean(0),'positive',sum(m[:,1]>0),'both3se',int(ok.sum()),'max gain',max(m[:,1]),'by rho',z.mean((1,2)))
    return dict(mean=m.tolist(),se=se.tolist(),by_rho=z.mean(1).tolist(),ok=ok.tolist())
def main(folder):
    result={}
    a=get('retention')
    r=check(a['best'],False,True)
    result['ret']=r
    hist=np.array(a['history'])
    print('full descent',np.where(hist[:,:,0].min(1)==1)[0][:3])
    for i,label in enumerate(a['labels']):
        h=hist[-1,i*12:i*12+12]
        v=np.array(r['mean'])[i*12:i*12+12,0]
        print(label,*[int(sum(s<=b)) for s in (h[:,1],v) for b in (.1100,.1043)],h[:,0].mean(),h[:,2].mean(),h[:,3].mean())
    for t in (0,999):
        a=read(folder,t)
        best=a['loss'].reshape(128,512).argmin(1)+512*np.arange(128)
        for s in (False,True):
            h=get('signed'+str(t)) if s else [v.tobytes().hex() for v in a['dna'][best]]
            print(t,s,'length',np.mean([bytes.fromhex(v)[112] for v in h[:12]]))
            result[str(t)+str(s)]=check(h[:12],s)
    curve=get('signed_curve')
    for s in (False,True):
        kernels['warp']=signed if s else flow
        d=cp.asarray(np.ascontiguousarray(read(folder,0)['dna']))
        v=[]
        for x in [-1,1]:
            q,l=run('warp',d,cp.asarray([[[x,0]]],dtype='f'))
            v.append(l.get().mean())
        print('initial mean square',s,np.mean(v))
        result['power'+str(s)]=float(np.mean(v))
    rate=[]
    for t in range(1,1000):
        a=read(folder,t)['dna'].reshape(128,4,512//4,32)
        rate.append(float((a[:,1:]!=a[:,:1]).any(3).mean()))
    result['edit_rate']=[np.mean(rate),np.mean(np.array(curve)[1:,3])]
    print(result['edit_rate'],curve[-1])
    save(OUT/'contrast_check.json',result)
if __name__=='__main__': main(Path(sys.argv[1]))
