"""E6 seeded sensory retention only."""
import sys
sys.dont_write_bytecode=True
from substrate import *
from bench import rng
N=12*512
def worlds(n,t,base):
    out=[]
    for j,r in enumerate((.2,.8)):
        w=data(n,1024,r,base,t,j)
        w[:,:,1]=.2*w[:,:,0]+.4*data(n,1024,r,base+1,t,j).prod(2)+.4*w[:,:,1]
        out.append(w)
    return out

def main(folder):
    sensor=np.zeros(32,'<u4')
    sensor[:2]=[(32768<<11)+520,(32768<<11)+1537]
    sensor[28]=2
    sensor.view('<i2')[48:50]=[-26214,26214]
    labels=[]
    gs=[]
    roots=[]
    for source,g0 in [('old',read(folder,999)['dna'][:N]),('fresh',genomes(N,seed=70101))]:
        for k in (1,8,64):
            mask=np.arange(N)%512<k
            for repair in (0,1):
                labels.append([source,k,repair])
                g=g0.copy()
                g[mask]=sensor
                gs.append(g)
                roots.append(mask)
    d=np.vstack(gs)
    desc=np.concatenate(roots)
    hist=[]
    for t in range(201):
        if t:
            new,info=reproduce(d,l,70102,t)
            p=info[:,0]
            assert (p//512==np.arange(len(p))//512).all()
            raw=rng(701,70102,t)
            raw.integers(2**32,size=len(p),dtype=np.uint32)
            j=raw.integers(2**32,size=(len(p),5),dtype=np.uint32)[:,1]%d[p,28]
            block=(info[:,1]==2)&((np.arange(len(p))//N)%2==1)&((d[p,j]>>11)==1)
            new[block]=d[p[block]]
            d=new
            desc=desc[p]
        w=worlds(12,t,70103)
        l=score(d,[np.tile(x,(len(labels),1,1)) for x in w])
        best=l.reshape(-1,512).argmin(1)+np.arange(len(d)//512)*512
        v=d[:,:24]
        x=(v>>6&15)==8
        dual=(x&(v&1024==0)).any(1)&(x&(v&1024!=0)).any(1)
        hist.append(np.stack([desc.reshape(-1,512).mean(1),l[best],dual.reshape(-1,512).sum(1),d[:,28].reshape(-1,512).mean(1)],1).tolist())
        if t%50==0: print(t,desc.mean(),l[best].mean(),flush=True)
    save(OUT/'retention.json',dict(labels=labels,metrics=['seed_descendant_share','best_mse','opposite_x_count','mean_length'],history=hist,best=[v.tobytes().hex() for v in d[best]]))
if __name__=='__main__': main(Path(sys.argv[1]))
