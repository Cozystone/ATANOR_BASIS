import numpy as np
# arrows in 21 directions ; how long a body lives grows with how well its arrow points to a hidden good one u: life = 264*(1+g*max(a,0)) ; 512 bodies, 20 M doings ; thirst makes lives of nearly one length, so spread .5 of the mean
def run(g,mut,new,seed,form='born',N=512,DO=39000,D=21,sub=1):
    r=np.random.default_rng(seed); un=lambda z: z/np.linalg.norm(z,axis=1,keepdims=True); Z=un(r.normal(size=(N,D))); A=lambda Z: np.linalg.norm(np.maximum(Z[:,:sub],0),axis=1) if sub>1 else np.maximum(Z[:,0],0); life=lambda Z: 264*(1+g*A(Z)); k=4.; end=r.random(N)*life(Z); t=0
    while True:
        i=int(end.argmin()); t=end[i]
        if t>DO: break
        j=int(r.integers(N-1)); j+=j>=i; to=i if form=='born' else int(r.integers(N)); Z[to]=un(Z[j:j+1]+mut*r.normal(size=(1,D)))[0] if r.random()>new else un(r.normal(size=(1,D)))[0]; end[i]=t+r.gamma(k)/k*life(Z[i:i+1])[0]
    return Z[:,0].mean(),life(Z).mean()/264
for g in (.3,1.):
    for new in (.02,):
        for mut in (.1,.05,.03,.02,.01):
            o=np.array([run(g,mut,new,s) for s in range(4)]); l=np.array([run(g,mut,new,s,'lot') for s in range(4)]); print(f"best arrow lives {1+g:.1f} times as long, turn {mut}: the living point {o[:,0].mean():+.2f} (+-{o[:,0].std():.2f}) to it, life x{o[:,1].mean():.2f} ; by lot {l[:,0].mean():+.2f}, x{l[:,1].mean():.2f}",flush=True)
