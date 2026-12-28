"""As law.py, but asks for the joint itself (not its change) from everything except the joint and its speed. Marked against the change over one second, so the numbers can be laid beside the rivals'."""
import numpy as np,torch,time,sys
from tissue import ARM
torch.set_grad_enabled(False); torch.set_num_threads(16)
Zs=np.load('out/d2short.npy',mmap_mode='r'); B=np.load('out/d2short_which.npy').astype(int); LT,LE=range(0,48),range(300,324); T=2273; H=8
mu=Zs[:60].reshape(-1,70).mean(0); sd=Zs[:60].reshape(-1,70).std(0)+1e-3
def get(ls): return torch.from_numpy((np.stack([Zs[l] for l in ls])-mu)/sd).float().clamp(-4,4)
P=[(i,j) for i in range(16) for j in range(16) if ARM[i]==ARM[j]]; I,J=map(list,zip(*P))
def linger(x,tau):      # what has lingered up to and with look t
    h=torch.zeros_like(x); s=torch.zeros_like(x[:,0])
    for t in range(x.shape[1]): s=s+(x[:,t]-s)/tau; h[:,t]=s
    return h
def feats(Z,kind):      # known at t: lingering up to t; the movement of look t+H
    q=Z[:,:-H,:16]; u=Z[:,:-H,54:]; un=Z[:,H:,54:]; one=torch.ones_like(q[...,:1]); out=[un,one]
    if kind=='movement only': return torch.cat(out,-1)
    p=lambda x,s:(s*x).clamp(min=0)
    for tau in(20,60,180):
        uq=u[...,I]*q[...,J]
        if kind=='signed': out.append(linger(uq,tau)*un[...,I]); continue
        if kind=='signed, by its spread': out.append(linger(uq,tau)/linger(u[...,I]**2,tau).clamp(min=.1)*un[...,I]); continue
        if kind=='sharp': k=linger(uq,tau)/(linger(u[...,I]**2,tau)*linger(q[...,J]**2,tau)).clamp(min=.01).sqrt(); out.append(k**3*un[...,I]); continue
        for a in(1,-1):
            for b in(1,-1):
                g=p(u[...,I],a)*p(q[...,J],b)
                if 'lit' in kind: th=torch.quantile(g[:,::7].reshape(-1,g.shape[-1])[:20000],.9,dim=0); g=(g/th-1).clamp(0,4)
                h=linger(g,tau); m=h.mean((0,1))+1e-6
                if 'above' in kind: h=(h/m-1).clamp(0,6)
                if 'own threshold' in kind: h=(h/m-1.5).clamp(0,6)
                for c in(1,-1):
                    x=h*p(un[...,I],c)
                    if 'both lit' in kind: th=torch.quantile(x[:,::7].reshape(-1,x.shape[-1])[:20000],.9,dim=0)+1e-6; x=(x/th-1).clamp(0,4)
                    out.append(x)
    return torch.cat(out,-1)
n=T-H; ago=np.zeros((len(LE),n),int); ok=np.zeros((len(LE),n),bool)
for k,l in enumerate(LE):
    s=0
    for i in range(1,T):
        if B[l,i]!=B[l,i-1]: s=i
        if i<n: ago[k,i]=i-s; ok[k,i]=i>300
A_,B_=get(LT),get(LE)
for kind in(sys.argv[1].split('/') if len(sys.argv)>1 else('movement only','signed','signed, by its spread','sharp','smooth','above','own threshold','lit','lit, both lit','above, both lit')):
    t0=time.time(); G=0; g=0
    for a in range(0,len(LT),8):
        X=feats(A_[a:a+8],kind)[:,40:]; Y=A_[a:a+8][:,H:,:16][:,40:]; X=X.reshape(-1,X.shape[-1]); G=G+X.T@X; g=g+X.T@Y.reshape(-1,16)
    s=G.diagonal().sqrt()+1e-6; best=None
    for r in(1e-3,1e-2,1e-1):
        W=torch.linalg.solve((G/s/s[:,None]).double()+r*torch.eye(len(G)).double(),(g/s[:,None]).double()).float()/s[:,None]; E=[]
        for a in range(0,len(LE),8): E.append((feats(B_[a:a+8],kind)@W-B_[a:a+8][:,H:,:16])**2)
        E=torch.cat(E); Q=(B_[:,H:,:16]-B_[:,:-H,:16])**2; m=lambda k:(1-E[torch.from_numpy(k&ok)].sum()/Q[torch.from_numpy(k&ok)].sum()).item(); v=[m(ago>=0),m(ago<38),m((ago>=38)&(ago<152)),m(ago>=152)]
        if best is None or v[0]>best[0]: best=v+[r]
    print(f'{kind:24s} cells {len(G):5d}  joints one second ahead: all %.3f | first 5 s %.3f | 5-20 s %.3f | after 20 s %.3f  (ridge %g, %.0f s)'%(*best,time.time()-t0),flush=True)
