"""A ruler for the tissue's idea: if the links were solved exactly on OTHER lives, do these overlaps carry the law 'what moved together of late will move together now'? One look ahead, joints. No brain here."""
import numpy as np,torch,time,sys
from tissue import ARM
torch.set_grad_enabled(False); torch.set_num_threads(16)
Zs=np.load('out/d2short.npy',mmap_mode='r'); B=np.load('out/d2short_which.npy').astype(int); LT,LE=range(0,48),range(300,324); T=2273
mu=Zs[:60].reshape(-1,70).mean(0); sd=Zs[:60].reshape(-1,70).std(0)+1e-3
def get(ls): Z=torch.from_numpy((np.stack([Zs[l] for l in ls])-mu)/sd).float().clamp(-4,4); return Z[:,:-1,:54],Z[:,1:,54:],Z[:,1:,:16]-Z[:,:-1,:16]      # felt now, movement about to be made, change of the joints it brings
P=[(i,j) for i in range(16) for j in range(16) if ARM[i]==ARM[j]]; I,J=map(list,zip(*P))
def linger(x,tau):
    h=torch.zeros_like(x); s=torch.zeros_like(x[:,0])
    for t in range(x.shape[1]): h[:,t]=s; s=s+(x[:,t]-s)/tau      # what lingered BEFORE this look
    return h
def feats(F,U,kind):
    q=F[...,:16]; lines=torch.cat([F,U,torch.ones_like(F[...,:1])],-1); out=[lines]
    if kind=='lines': return lines
    pos=lambda x:torch.cat([x.clamp(min=0),(-x).clamp(min=0)],-1)
    for tau in(20,60,180):
        if kind=='signed': h=linger(U[...,I]*q[...,J],tau); out.append(h*U[...,I]); continue
        if kind=='signed, right pace': pu=torch.cat([U[:,:1],U[:,:-1]],1); h=linger(pu[...,I]*q[...,J],tau); out.append(h*U[...,I]); continue
        if kind=='signed, sharp': pu=torch.cat([U[:,:1],U[:,:-1]],1); h=linger(pu[...,I]*q[...,J],tau)/linger(pu[...,I]**2,tau).clamp(min=.1); out.append(torch.sign(h)*(h.abs()-.5).clamp(min=0)*U[...,I]); continue
        for a in(1,-1):
            for b in(1,-1):
                g=(a*U[...,I]).clamp(min=0)*(b*q[...,J]).clamp(min=0)
                if kind=='as in the sheet': th=torch.quantile(g[:,::7].reshape(-1,g.shape[-1])[:20000],.9,dim=0); x=(g/th-1).clamp(0,4)
                else: x=g
                h=linger(x,tau)
                for c in(1,-1):
                    u=(c*U[...,I]).clamp(min=0)
                    if kind=='as in the sheet': k=h*u; th=torch.quantile(k[:,::7].reshape(-1,k.shape[-1])[:20000],.9,dim=0); out.append((k/(th+1e-6)-1).clamp(0,4))
                    if kind=='smooth': out.append(h*u)
                    if kind=='above its mean': out.append((h/(h.mean((0,1))+1e-6)-1).clamp(0,6)*u)
                    if kind=='above twice its mean': out.append((h/(h.mean((0,1))+1e-6)-2).clamp(0,6)*u)
    return torch.cat(out,-1)
ago=np.zeros((len(LE),T-1),int)
for k,l in enumerate(LE):
    s=0
    for i in range(1,T):
        if B[l,i]!=B[l,i-1]: s=i
        ago[k,i-1]=i-s
A_,B_=get(LT),get(LE)
for kind in(sys.argv[1].split(',') if len(sys.argv)>1 else('lines','signed','signed+pace','as in the sheet','smooth','above its mean','above twice its mean')):
    kind={'signed+pace':'signed, right pace','signed+sharp':'signed, sharp'}.get(kind,kind); t0=time.time(); G=0; g=0
    for a in range(0,len(LT),8):
        X=feats(A_[0][a:a+8],A_[1][a:a+8],kind)[:,20:]; Y=A_[2][a:a+8][:,20:]; X=X.reshape(-1,X.shape[-1]); G=G+X.T@X; g=g+X.T@Y.reshape(-1,16)
    s=G.diagonal().sqrt()+1e-6; best=None
    for r in(1e-3,1e-2,1e-1):
        W=torch.linalg.solve((G/s/s[:,None]).double()+r*torch.eye(len(G)).double(),(g/s[:,None]).double()).float()/s[:,None]; E=[]
        for a in range(0,len(LE),8): X=feats(B_[0][a:a+8],B_[1][a:a+8],kind); E.append((X@W-B_[2][a:a+8])**2)
        E=torch.cat(E); Q=B_[2]**2; m=lambda k:(1-E[torch.from_numpy(k)].sum()/Q[torch.from_numpy(k)].sum()).item(); v=[m(ago>=20),m((ago<38)&(ago>=0)),m((ago>=38)&(ago<152)),m(ago>=152)]
        if best is None or v[0]>best[0]: best=v+[r]
    print(f'{kind:26s} cells {len(G):5d}  joints one look ahead: all %.3f | first 5 s %.3f | 5-20 s %.3f | after 20 s %.3f  (ridge %g, %.0f s)'%(*best,time.time()-t0),flush=True)
