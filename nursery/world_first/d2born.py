"""Pricing the world of hidden bodies with rivals that were taught as much as a brain would be. No brain here.
Question, the same for all: 1.06 s ahead, answered as it lives, told the movements meant in between.
  blank  one plain sum that starts empty in every life, mended exactly, with fading (8 tries)
  born   one plain sum per feeling that starts from what 240 other lives taught it: the average sum, and in which directions sums differ from body to body (learnt by EM); it expects slow change (8 tries)
  bank   several born sums side by side and the one that has lately fitted best is used, a fresh one when none fits (8 tries). A mindless memory made by hand: told beside, never a part of a brain
  told   born sums, one for each body, told which body it is: the ceiling for a sum that knows and never forgets
Short lives: 5 minutes, a body stays 20 to 60 s. Taught on lives 0-239, tries picked on 240-279, marks on 300-399. Hour lives: 60 minutes, a body stays 1 to 4 minutes; same teaching, tries picked on lives 0-3, marks on 4-7, after the first 20 minutes.
python d2born.py -> out/d2born.txt"""
import numpy as np,torch,time
torch.set_grad_enabled(False); D='cuda'; K=220; F=K+1; t0=time.time(); f_=open('out/d2born.txt','w'); G3=((0,16),(16,32),(32,54))
def say(*a): s=' '.join(map(str,a)); print(s,flush=True); f_.write(s+'\n'); f_.flush()
Zs=torch.from_numpy(np.load('out/d2short.npy')).double(); Bs=np.load('out/d2short_which.npy').astype(int); Zh=torch.from_numpy(np.load('out/d2hour.npy')).double(); Bh=np.load('out/d2hour_which.npy').astype(int)
mu,sd=Zs[:240].mean((0,1)),Zs[:240].std((0,1))+1e-3; Zs=((Zs-mu)/sd).clamp(-5,5); Zh=((Zh-mu)/sd).clamp(-5,5)
def raw(Z,H): N=Z.shape[1]; t=torch.arange(2,N-H); return torch.cat([Z[:,t-j] for j in range(3)]+[Z[:,t+j,54:] for j in range(1,H+1)],-1),Z[:,t+H,:54]-Z[:,t,:54]   # feelings and movements of the last three looks, movements to come
class Eye:   # the 220 widest directions of what is known, the same for every rival
    def __init__(s,H): X,_=raw(Zs[:240:2],H); X=X.reshape(-1,X.shape[-1]).to(D); s.m=X.mean(0); C=(X-s.m).T@(X-s.m)/len(X); e,V=torch.linalg.eigh(C); s.V=V[:,-K:]/(e[-K:].clamp(min=0)+1e-4).sqrt(); s.H=H; s.kept=(e[-K:].sum()/e.sum()).item()
    def __call__(s,Z): X,Y=raw(Z,s.H); P=torch.stack([torch.cat([(x.to(D)-s.m)@s.V,torch.ones(len(x),1,device=D).double()],1).cpu() for x in X]); return P,Y
E={H:Eye(H) for H in(1,8)}; say('kept of the spread',{H:round(E[H].kept,5) for H in E})
def teach(H,kap,steps=25):   # EM: what differs from body to body, and how much is noise
    X,Y=E[H](Zs[:240]); Gb,gb,yy,nb=[],[],[],[]
    for l in range(240):
        b=Bs[l]; N=len(b); t=np.arange(2,N-H); same=np.array([(b[i-2:i+H+1]==b[i]).all() for i in t])
        for k in range(4):
            i=torch.from_numpy(np.where(same&(b[t]==k))[0])
            if len(i)<60: continue
            x,y=X[l,i].to(D),Y[l,i].to(D); Gb.append(x.T@x/kap); gb.append(x.T@y/kap); yy.append((y**2).sum(0)/kap); nb.append(len(i)/kap)
    Gb,gb,yy,nb=torch.stack(Gb),torch.stack(gb),torch.stack(yy),torch.tensor(nb,device=D).double(); B=len(Gb); I=torch.eye(F,device=D).double()
    W=torch.linalg.solve(Gb.sum(0)+I,gb.sum(0)).T; s2=((yy.sum(0)-(W*gb.sum(0).T).sum(1))/nb.sum()).clamp(min=1e-4); P0=(.02*I).repeat(54,1,1)
    for it in range(steps):
        Pi=torch.cholesky_inverse(torch.linalg.cholesky(P0+1e-9*I)); sm=torch.zeros_like(W); sC=torch.zeros_like(P0); rs=torch.zeros_like(s2); ms=[]
        for a in range(0,B,60):
            C=torch.cholesky_inverse(torch.linalg.cholesky(Gb[a:a+60,None]/s2[None,:,None,None]+Pi)); r=gb[a:a+60].transpose(1,2)/s2[None,:,None]+torch.einsum('oij,oj->oi',Pi,W); m=torch.einsum('boij,boj->boi',C,r); ms.append(m); sC+=C.sum(0)
            rs+=(yy[a:a+60]-2*torch.einsum('boi,bio->bo',m,gb[a:a+60])+torch.einsum('boi,bij,boj->bo',m,Gb[a:a+60],m)+torch.einsum('boij,bji->bo',C,Gb[a:a+60])).sum(0)
        m=torch.cat(ms); W=m.mean(0); d=m-W; P0=(sC+torch.einsum('boi,boj->oij',d,d))/B; s2=(rs/nb.sum()).clamp(min=1e-5)
    return W,P0,s2
def g3(x): return torch.stack([x[...,a:b].sum(-1) for a,b in G3],-1)
def born(X,Y,H,pri,tries,which=None):   # Kalman, one filter per feeling; which: told the body
    L,T=X.shape[:2]; C=len(tries); M=4 if which is not None else 1; lot=max(1,96//(C*M))
    if L>lot: return torch.cat([born(X[a:a+lot],Y[a:a+lot],H,pri,tries,None if which is None else which[a:a+lot]) for a in range(0,L,lot)])
    Er=torch.zeros(L,C,T,3); ar=torch.arange(L,device=D)
    W=torch.stack([pri[k][0] for k,q in tries]).to(D)[None,:,None].repeat(L,1,M,1,1); P0=torch.stack([pri[k][1] for k,q in tries])[None]; P=P0[:,:,None].repeat(L,1,M,1,1,1); R=torch.stack([k*pri[k][2] for k,q in tries])[None]; q=torch.tensor([q for k,q in tries],device=D).double()[None,:,None,None,None]
    for t in range(T):
        k=torch.zeros(L,dtype=int,device=D) if which is None else torch.from_numpy(which[:,t+2]).to(D); x,y=X[:,t].to(D),Y[:,t].to(D); Er[:,:,t]=g3((torch.einsum('lf,lcof->lco',x,W[ar,:,k])-y[:,None])**2).cpu(); u=t-H
        if u<0 or t%2: continue
        if which is not None:
            k=torch.from_numpy(which[:,u+2]).to(D); ok=torch.from_numpy((which[:,u:u+3+H]==which[:,u+2][:,None]).all(1)).to(D).double()[:,None,None]
        else: ok=1.
        x,y=X[:,u].to(D),Y[:,u].to(D); p=P[ar,:,k]
        if which is None: p=p+2*q*P0
        v=torch.einsum('lcofg,lg->lcof',p,x); d=R/2+torch.einsum('lcof,lf->lco',v,x); w=W[ar,:,k]; e=(y[:,None]-torch.einsum('lf,lcof->lco',x,w))*ok; W[ar,:,k]=w+v*(e/d)[...,None]; P[ar,:,k]=p-(v*(ok[...,None] if which is not None else 1.))[...,None]*v[...,None,:]/d[...,None,None]
    return Er
def blank(X,Y,H,tries):
    L,T=X.shape[:2]; C=len(tries); Er=torch.zeros(L,C,T,3); A=torch.zeros(L,C,F,F,device=D).double(); g=torch.zeros(L,C,F,54,device=D).double(); W=torch.zeros_like(g); lam=torch.tensor([np.exp(-.132/a) for a,_ in tries],device=D).double()[None,:,None,None]; I=torch.stack([torch.eye(F,device=D).double()*r for _,r in tries])[None]
    for t in range(T):
        x,y=X[:,t].to(D),Y[:,t].to(D); Er[:,:,t]=g3((torch.einsum('lf,lcfo->lco',x,W)-y[:,None])**2).cpu(); u=t-H
        if u<0: continue
        x,y=X[:,u].to(D),Y[:,u].to(D); A=lam*A+(x[:,:,None]*x[:,None])[:,None]; g=lam*g+(x[:,:,None]*y[:,None])[:,None]
        if t%4==0: W=torch.cholesky_solve(g,torch.linalg.cholesky(A+I))
    return Er
def bank(X1,Y1,X8,Y8,p1,p8,tries,M=6):   # recognition by the next look, answer by the one that fitted best of late
    L,T=X8.shape[:2]; C=len(tries); Er=torch.zeros(L,C,T,3); ar=torch.arange(L,device=D)[:,None].expand(L,C); ac=torch.arange(C,device=D)[None].expand(L,C); lam=torch.tensor([np.exp(-.132/a) for a,_ in tries],device=D).double()[None,:,None]; edge=torch.tensor([b for _,b in tries],device=D).double()[None]; dl=torch.tensor([max(2,int(a/.132)) for a,_ in tries],device=D)[None]
    k1,k8=p1[0],p8[0]; (w1,q1,s1),(w8,q8,s8)=p1[1],p8[1]; J=slice(0,32); W1=w1[J][None,None,None].repeat(L,C,M+1,1,1); P1=q1[J][None,None,None].repeat(L,C,M+1,1,1,1); W8=w8[None,None,None].repeat(L,C,M+1,1,1); P8=q8[None,None,None].repeat(L,C,M+1,1,1,1)   # member M stays the fresh one
    used=torch.ones(L,C,dtype=int,device=D); like=torch.zeros(L,C,M+1,device=D).double(); now=torch.zeros(L,C,dtype=int,device=D); past=[now.clone()]*64; mem=torch.arange(M+1,device=D)[None,None]
    def mend(W,P,x,y,R,k,ok):
        p=P[ar,ac,k]; w=W[ar,ac,k]; v=torch.einsum('lcofg,lcg->lcof',p,x); d=R+torch.einsum('lcof,lcf->lco',v,x); e=(y-torch.einsum('lcf,lcof->lco',x,w))*ok[...,None]; W[ar,ac,k]=w+v*(e/d)[...,None]; P[ar,ac,k]=p-(v*ok[...,None,None])[...,None]*v[...,None,:]/d[...,None,None]
    for t in range(T):
        if t>0:   # what was felt just now, judged by every member
            x=X1[:,t-1].to(D); y=Y1[:,t-1,J].to(D); v=torch.einsum('lcmofg,lg->lcmof',P1,x); d=k1*s1[J]+torch.einsum('lcmof,lf->lcmo',v,x); e=y[:,None,None]-torch.einsum('lf,lcmof->lcmo',x,W1); like=lam*like+(1-lam)*(-.5*(e*e/d+d.log()).sum(-1)); s=like.masked_fill((mem>=used[...,None])&(mem<M),-1e18); s[...,M]=torch.where(used<M,s[...,M]-edge,torch.full_like(edge,-1e18).expand(L,C)); b=s.argmax(-1); new=b==M
            if new.any(): i,c=torch.where(new); u=used[i,c]; W1[i,c,u]=w1[J]; P1[i,c,u]=q1[J]; W8[i,c,u]=w8; P8[i,c,u]=q8; like[i,c,u]=like[i,c,M]; b=torch.where(new,used,b); used=used+new.long()
            now=b
        past[t%64]=now; x,y=X8[:,t].to(D),Y8[:,t].to(D); Er[:,:,t]=g3((torch.einsum('lf,lcof->lco',x,W8[ar,ac,now])-y[:,None])**2).cpu()
        if t<60:
            if t<1: continue
        o=torch.stack([past[(t-j)%64] for j in range(min(t+1,48))],-1); h=torch.arange(o.shape[-1],device=D)[None,None]; st=lambda n:((o==now[...,None])|(h>n[...,None])).all(-1).double()
        u=t-1-dl; ok=st(dl+2)*(u>=0); uu=u.clamp(min=0).expand(L,C); mend(W1,P1,X1[ar.cpu(),uu.cpu()].to(D),Y1[ar.cpu(),uu.cpu()][...,J].to(D),k1*s1[J],now,ok)
        if t%2==0: u=t-8-(dl//2); ok=st(8+dl//2+2)*(u>=0); uu=u.clamp(min=0).expand(L,C); mend(W8,P8,X8[ar.cpu(),uu.cpu()].to(D),Y8[ar.cpu(),uu.cpu()].to(D),k8*s8/2,now,ok)
    return Er,used.double().mean(0).cpu().numpy()
def when(B,T):   # looks since this body came, and which visit it is
    L=len(B); ba,vi=np.zeros((L,T),int),np.zeros((L,T),int)
    for l in range(L):
        s=0; met={}
        for i in range(T+2):
            if i==0 or B[l,i]!=B[l,i-1]: s=i; met[B[l,i]]=met.get(B[l,i],0)+1
            if i>=2: ba[l,i-2]=i-s; vi[l,i-2]=met[B[l,i]]
    return ba,vi
def sh(Er,Q,m): m=torch.from_numpy(np.array(m)).double()[...,None]; return (1-(Er*m).sum(1)/((Q*m).sum(1)+1e-9)).numpy()   # [life, 3], a life without such moments left out below
if __name__=='__main__':
    P8={k:teach(8,k) for k in(2.,8.)}; P1={2.:teach(1,2.)}; say('taught %.0f s'%(time.time()-t0),{k:np.round([v[2][a:b].mean().item() for a,b in G3],3).tolist() for k,v in P8.items()})
    BT=[(a,r) for a in(20.,45.,120.,1e9) for r in(3.,30.)]; QT=[(k,q) for k in(2.,8.) for q in(3e-4,1e-3,3e-3,1e-2)]; MT=[(a,e) for a in(.5,1.,2.,4.) for e in(0.,3.)]
    for nm,Z,B,pi,mk,skip in(('short',Zs,Bs,range(240,280),range(300,400),230),('hour',Zh,Bh,range(4),range(4,8),9090)):
        al=list(pi)+list(mk); n=len(pi); X8,Y8=E[8](Z[al]); X1,Y1=E[1](Z[al]); B_=B[al]; T=X8.shape[1]; X1,Y1=X1[:,:T],Y1[:,:T]; Q=g3(Y8**2); late=np.broadcast_to(np.arange(T)[None]>=skip,(len(al),T)); ba,vi=when(B_,T); got={}
        def pick(fn,tr,nm2):
            e=fn(slice(0,n),tr); s=np.array([sh(e[:,c],Q[:n],late[:n]).mean() for c in range(len(tr))]); c=int(s.argmax()); say(f'  {nm} {nm2} tries',[f'{a}/{b} {x:.3f}' for (a,b),x in zip(tr,s)],'picked',tr[c],'%.0f s'%(time.time()-t0)); return e[:,c] if nm=='never' else fn(slice(n,None),[tr[c]])[:,0]
        got['blank']=pick(lambda s,tr:blank(X8[s],Y8[s],8,tr),BT,'blank'); got['born']=pick(lambda s,tr:born(X8[s],Y8[s],8,P8,tr),QT,'born')
        kb=2. if sh(born(X8[:n],Y8[:n],8,P8,[(2.,0.)],B_[:n])[:,0],Q[:n],late[:n]).mean()>sh(born(X8[:n],Y8[:n],8,P8,[(8.,0.)],B_[:n])[:,0],Q[:n],late[:n]).mean() else 8.
        def bk(s,tr):
            out=[]; idx=list(range(*s.indices(len(al)))); lot=max(1,40//len(tr))
            for a in range(0,len(idx),lot): j=idx[a:a+lot]; e,u=bank(X1[j],Y1[j],X8[j],Y8[j],(2.,P1[2.]),(kb,P8[kb]),tr); out.append(e)
            say('   members used, mean',np.round(u,1).tolist()); return torch.cat(out)
        got['bank']=pick(bk,MT,'bank'); got['told']=born(X8[n:],Y8[n:],8,P8,[(kb,0.)],B_[n:])[:,0]; say(f'  told uses {kb}')
        Q2,l2,b2,v2=Q[n:],late[n:],ba[n:],vi[n:]
        for wn,m in(('all',l2),('new body, first 5 s',(b2<38)&(v2==1)&l2),('body back, first 5 s',(b2<38)&(v2>1)&l2),('new body, 5 to 20 s',(b2>=38)&(b2<152)&(v2==1)&l2),('body back, 5 to 20 s',(b2>=38)&(b2<152)&(v2>1)&l2),('after 20 s',(b2>=152)&l2)):
            keep=m.sum(1)>30
            if keep.sum()<3: say(f'{nm:6s} {wn:22s} too few'); continue
            say(f'{nm:6s} {wn:22s} '+' | '.join('%s j %.2f s %.2f sk %.2f all %.3f'%(k,*sh(e,Q2,m)[keep].mean(0),sh(e,Q2,m)[keep].mean()) for k,e in got.items())+' | room above born, joints %.3f +- %.3f, all %.3f'%((lambda d:(d[:,0].mean(),d[:,0].std()/len(d)**.5,d.mean()))(sh(got['told'],Q2,m)[keep]-sh(got['born'],Q2,m)[keep])))
        say(f'{nm} done %.0f s, %.1f GB'%(time.time()-t0,torch.cuda.max_memory_allocated()/1e9))
