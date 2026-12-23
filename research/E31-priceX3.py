"""Price of the mixed rooms, second make. Right after beat 24, nobody starves.   python priceX3.py full | told | KEEP WEIGHT SHARP
full: sixteen guesses about the rules, follows the one that has erred least.   KEEP WEIGHT SHARP: one plain memory; a past beat counts KEEP^age, times WEIGHT for each sign that shows another face than now."""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I, roomsX as R
from infant2 import K,L,D
torch.set_num_threads(2); I.Base.floor=.2; who=sys.argv[1]; smart=who in('full','told'); n0=80; n=32*n0; g=torch.Generator().manual_seed(7); w=R.WX(n,g); w.set(R.MIX.repeat_interleave(n0,0)); i=torch.arange(n)
Hx=torch.zeros(n,2*L,D); Hf=torch.ones(n,2*L,4); G=[(a,b,c) for a in (0,1) for b in (0,1) for c in range(4)]; J=len(G); Hr=torch.zeros(J,n,2*L); s=torch.ones(J,n); err=torch.zeros(J,n); know=torch.full((n,K+1),-1); hit=torch.zeros(n,2); tot=[0,0]
for t in range(L):
    w.sense(); f=torch.cat([torch.ones(n,1),1-2.*w.face],1); real=w.look.abs().sum(2)>0; T=2*t; S=torch.zeros(J,n,K); x=w.look; X=Hx[:,:T]
    if t:
        k=(20*(x@X.transpose(1,2)-1)).exp() if smart else (float(sys.argv[3+0])*(x@X.transpose(1,2)-1)).exp()
        if smart:
            inv=torch.linalg.inv(X.transpose(1,2)@X+.1*torch.eye(D))
            for j,(a,b,c) in enumerate(G):
                r=Hr[j,:,:T]*Hf[:,:T,c]; y=x@(inv@(X*r[:,:,None]).sum(1)[:,:,None]) if a else k@r[:,:,None]; S[j]=y[:,:,0]*f[:,c,None]*(s[j][:,None] if b else 1)
        else:
            age=t-1-torch.arange(t).repeat_interleave(2); dif=(Hf[:,:T,1:]!=f[:,None,1:]).sum(2); S[0]=((k*float(who)**age*(float(sys.argv[2])**dif)[:,None])@Hr[0,:,:T,None])[:,:,0]
    m=(err+torch.arange(J)[:,None]*1e-3).argmin(0) if who=='full' else w.mix[:,0]*8+w.mix[:,1]*4+w.mix[:,3] if who=='told' else torch.zeros(n,dtype=torch.long)
    y=S[m,i]+torch.rand(n,K,generator=g)*1e-7; y[~real]=-9e9; to=y.argmax(1); has=know==to[:,None]; u=((know<0).float()+1e-6)*torch.rand(n,K+1,generator=g); a=torch.where(has.any(1),has.long().argmax(1),u.argmax(1)); r,e,ok,p,_=w.step(a); know[i,a]=e
    ee=e.clamp(max=K-1); got=(e<K)&real[i,ee]; sg=torch.where(w.v[i,ee]>0,1.,-1.)*got; other=real.clone(); other[i,ee]=False; oi=other.long().argmax(1)
    if smart:
        yy=S[:,i,ee]; wrong=(torch.sign(yy)!=sg)&got&(yy.abs()>0); err=err*.93+wrong
        for j,(a_,b,c) in enumerate(G):
            if b: s[j]=torch.where(wrong[j]&(yy[j].abs()>.2),-s[j],s[j])
            Hr[j,:,T]=sg*(s[j] if b else 1); Hr[j,:,T+1]=-Hr[j,:,T]
    else: Hr[0,:,T]=sg; Hr[0,:,T+1]=-sg
    Hx[:,T]=x[i,ee]*got[:,None]; Hx[:,T+1]=x[i,oi]*got[:,None]; Hf[:,T]=Hf[:,T+1]=f; q=int(t>=24); hit[:,q]+=ok; tot[q]+=1
q=(hit[:,1]/tot[1]).view(32,n0).mean(1); by=lambda m:f"{float(q[m].mean()):.2f}"; M=R.MIX
print(f"{' '.join(sys.argv[1:]):14s} lived {by(~R.HELD)} held {by(R.HELD)} | first 24 beats {float(hit[:,0].mean()/tot[0]):.2f} | sign means nothing {by(M[:,3]==0)} means something {by(M[:,3]>0)} | flip off {by(M[:,1]==0)} on {by(M[:,1]>0)} | look off {by(M[:,0]==0)} on {by(M[:,0]>0)}",flush=True)
