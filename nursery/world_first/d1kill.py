"""The killing test of design D1. 1,024 cells of one kind, own-hold .1 s to 60 s, one link in ten, tiring; every arm foresees what is felt one look and eight looks (1.06 s) later and is told the movements made in between.
Arms, eight tries of its own numbers each: line (no tissue, solved), solved (unlearnt tissue, tip solved), tip (unlearnt tissue, tip learnt as it lives), rule (D1: trace x own error, as it lives), grad (same tissue, same single pass, gradient through 64 looks, Adam).
Tries are picked on lives 1-4 by the held-out clip of the same kind; the marks come from lives 5-8. python d1kill.py ARM -> out/d1_ARM.txt"""
import sys,time,numpy as np,torch
arm=sys.argv[1]; D='cuda'; N,M=27273,2700; n,K=1024,102; HZ=(1,8); KN=('same','quicker','sweep','held'); CK=(6818,13636,27273); f_=open(f'out/d1_{arm}.txt','w')
def say(*a): s=' '.join(map(str,a)); print(s,flush=True); f_.write(s+'\n'); f_.flush()
Z=torch.from_numpy(np.load('out/d1lives.npy')).to(D); mu,sd=Z[:,:N].mean(1,keepdim=True),Z[:,:N].std(1,keepdim=True)+1e-3; Z=((Z-mu)/sd).clamp(-5,5); L=8; S,U_=Z[...,:54],Z[...,54:]
clip=lambda k:(N+k*M,N+(k+1)*M)
def share(E,B): e,b=E.mean(-2),B.mean(-2); return torch.stack([1-e[...,a:c].sum(-1)/b[...,a:c].sum(-1) for a,c in((0,16),(16,32),(32,54))],-1)   # joints, speed, skin
def coming(u,t,H): return torch.cat([u[...,t+j,:] for j in range(1,H+1)],-1)
def pick(R,names):   # R [life, try, kind, ahead, 3]
    m=R[:4,:,0,1].mean(-1).mean(0); b=int(m.argmax()); say('tries',[f'{a} {x:.3f}' for a,x in zip(names,m.tolist())],'picked',names[b]); X=R[4:,b]
    for h in(0,1):
        for k in range(X.shape[1]): v=X[:,k,h]; say(f'  {arm:6s} {HZ[h]*.132:.2f} s ahead {KN[k]:8s} joints %.3f speed %.3f skin %.3f  all %.3f +- %.3f'%(*v.mean(0).tolist(),v.mean().item(),v.mean(-1).std().item()/2))
g=torch.Generator().manual_seed(5); hold=torch.logspace(np.log10(.1),np.log10(60),n); al=torch.exp(-.132/hold).to(D); ga=(1-al).clamp(min=.05); I=torch.stack([torch.randperm(n,generator=g)[:K] for _ in range(n)]).to(D); W0=(torch.randn(n,K,generator=g)/K**.5).to(D); U0=(torch.randn(n,70,generator=g)/70**.5).to(D); b0=(torch.rand(n,generator=g)*.5).to(D)
def step(x,h,f,r,W,U): pre=r[:,I]; h=al*h+ga*((W*pre).sum(2)+(U@x[...,None])[...,0]+b0); r=(h-.3*f).clamp(0,4); return h,.98*f+.02*r,r,pre
def solve(P,Y,lam): P=P.double(); G=P.T@P; G.diagonal().add_(lam); return torch.linalg.solve(G,P.T@Y.double()).float()
t0=time.time(); one=lambda P:torch.cat([P,torch.ones_like(P[...,:1])],-1); T=Z.shape[1]
if arm in('line','solved'):
    tries=[(8,l) for l in(3.,30.,300.,3000.)]+[(1,l) for l in(3.,30.,300.,3000.)] if arm=='line' else [(ga_,l) for ga_ in(.5,.9) for l in(3.,30.,300.,3000.)]; R=torch.zeros(L,8,4,2,3)
    if arm=='solved':
        A={}
        for gn in(.5,.9):
            h=f=r=torch.zeros(L,n,device=D); O=torch.zeros(L,T,n)
            with torch.no_grad():
                for t in range(T): h,f,r,_=step(Z[:,t],h,f,r,(W0*gn).expand(L,-1,-1),U0.expand(L,-1,-1)); O[:,t]=r.cpu()
            A[gn]=O
    for l in range(L):
        for c,(w,lam) in enumerate(tries):
            base=torch.cat([torch.roll(Z[l],j,0) for j in range(w)],1) if arm=='line' else torch.cat([A[w][l].to(D),Z[l]],1)
            for i,H in enumerate(HZ):
                P=one(torch.cat([base]+[torch.roll(U_[l],-j,0) for j in range(1,H+1)],1)); q=torch.arange(200,N-H,device=D); X=solve(P[q],S[l,q+H]-S[l,q],lam)
                for k in range(4): lo,hi=clip(k); q=torch.arange(lo+30,hi-H,device=D); y=S[l,q+H]-S[l,q]; R[l,c,k,i]=share((P[q]@X-y)**2,y**2).cpu()
    pick(R,[f'{a}/{b}' for a,b in tries]); say('%.0f s'%(time.time()-t0)); sys.exit()
C=8; B=L*C; z=Z.repeat_interleave(C,0); s,u=z[...,:54],z[...,54:]
if arm=='tip': tries=[(a,0.,b) for b in('cell','link') for a in((.01,.03,.1,.3) if b=='cell' else(1e-4,3e-4,1e-3,3e-3))]
if arm=='rule': tries=[(a,c,b) for b in('cell','link') for a in((.03,.1) if b=='cell' else(3e-4,1e-3)) for c in((.1,.4) if b=='cell' else(3e-5,3e-4))]
if arm=='grad': tries=[(a,gn,'adam') for a in(1e-4,3e-4,1e-3,3e-3) for gn in(.5,.9)]
col=lambda i:torch.tensor([float(x[i]) for x in tries]*L,device=D)[:,None,None]; link=torch.tensor([x[2]=='link' for x in tries]*L,device=D)[:,None,None]
W=(W0*.9).repeat(B,1,1) if arm!='grad' else W0*col(1); U=U0.repeat(B,1,1); TIP=[torch.zeros(B,54,n+70+16*H+1,device=D) for H in HZ]
inp=lambda r,t,H:one(torch.cat([r,z[:,t],coming(u,t,H)],-1))
def exam():
    R=torch.zeros(B,4,2,3)
    with torch.no_grad():
        for k in range(4):
            lo,hi=clip(k); h=f=r=torch.zeros(B,n,device=D); E=[[0,0],[0,0]]
            for t in range(lo,hi-8):
                h,f,r,_=step(z[:,t],h,f,r,W,U)
                if t>=lo+30:
                    for i,H in enumerate(HZ): y=s[:,t+H]-s[:,t]; p=(TIP[i]@inp(r,t,H)[...,None])[...,0]; E[i][0]=E[i][0]+(p-y)**2; E[i][1]=E[i][1]+y**2
            for i in(0,1): R[:,k,i]=share(E[i][0][:,None],E[i][1][:,None]).cpu()
    return R.view(L,C,4,2,3)
h=f=r=torch.zeros(B,n,device=D)
if arm=='grad':
    P=[W.clone().requires_grad_(),U.clone().requires_grad_()]+[x.requires_grad_() for x in TIP]; W,U=P[0],P[1]; TIP=P[2:]; m1=[torch.zeros_like(p) for p in P]; m2=[torch.zeros_like(p) for p in P]; lr=col(0); k_=0; sg=torch.cuda.amp.GradScaler(enabled=False)
    for t in range(0,N-72,64):
        h,f,r=h.detach(),f.detach(),r.detach(); loss=0.
        for j in range(t,t+64):
            h,f,r,_=step(z[:,j],h,f,r,W,U)
            for i,H in enumerate(HZ): loss=loss+(((TIP[i]@inp(r,j,H)[...,None])[...,0]-(s[:,j+H]-s[:,j]))**2).mean(1).sum()/64
        G=torch.autograd.grad(loss,P); k_+=1
        with torch.no_grad():
            nn=torch.sqrt(sum((x**2).flatten(1).sum(1) for x in G))[:,None,None]; cl=(1/(nn+1e-6)).clamp(max=1.)
            for p,x,a,b in zip(P,G,m1,m2): x=x*cl; a.mul_(.9).add_(.1*x); b.mul_(.999).add_(.001*x*x); p.sub_(lr*(a/(1-.9**k_))/((b/(1-.999**k_)).sqrt()+1e-8))
        if any(t<c<=t+64 for c in CK[:2]): X=exam(); say(f'lived {t*.132/60:.0f} min, tries on the same kind 1 s ahead',np.round(X[:,:,0,1].mean(-1).mean(0).numpy(),3),'%.0f s'%(time.time()-t0))
else:
    torch.set_grad_enabled(False); eW=torch.zeros(B,n,K,device=D); eU=torch.zeros(B,n,70,device=D); hist=[None]*9; lt,lr=col(0),col(1); vT=[torch.zeros_like(x) for x in TIP]; vW,vU=torch.zeros_like(W),torch.zeros_like(U); k_=0
    for t in range(N):
        h,f,r,pre=step(z[:,t],h,f,r,W,U)
        if arm=='rule': on=((r>0)&(r<4)).float()[...,None]; eW=al[:,None]*eW+ga[:,None]*pre; eU=al[:,None]*eU+ga[:,None]*z[:,t][:,None]; hist[t%9]=(r,eW,eU,on)
        else: hist[t%9]=(r,)
        if t<60: continue
        k_+=1; dW=dU=0
        for i,H in enumerate(HZ):
            o=hist[(t-H)%9]; q=inp(o[0],t-H,H); e=s[:,t]-s[:,t-H]-(TIP[i]@q[...,None])[...,0]
            if arm=='rule': a=(e[:,None]@TIP[i][:,:,:n])[:,0,:,None]*o[3]; dW=dW+a*o[1]; dU=dU+a*o[2]; nn=(o[1]**2).sum(2,keepdim=True)+(o[2]**2).sum(2,keepdim=True)+1.
            d=e[...,None]*q[:,None]; vT[i].mul_(.999).add_(.001*d*d); TIP[i].add_(lt*torch.where(link,d/((vT[i]/(1-.999**k_)).sqrt()+1e-3),d/((q*q).sum(1)[:,None,None]+1.)))
        if arm=='rule': vW.mul_(.999).add_(.001*dW*dW); vU.mul_(.999).add_(.001*dU*dU); c=1-.999**k_; W.add_(lr*torch.where(link,dW/((vW/c).sqrt()+1e-3),dW/nn)); U.add_(lr*torch.where(link,dU/((vU/c).sqrt()+1e-3),dU/nn))
        if t+1 in CK[:2]: X=exam(); say(f'lived {t*.132/60:.0f} min, tries on the same kind 1 s ahead',np.round(X[:,:,0,1].mean(-1).mean(0).numpy(),3),'%.0f s'%(time.time()-t0))
pick(exam(),['/'.join(map(str,x)) for x in tries]); say('%.0f s, memory %.1f GB'%(time.time()-t0,torch.cuda.max_memory_allocated()/1e9))
