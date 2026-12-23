"""The strongest plain habit in the mixed rooms: one memory, looks kept apart by lamp (SPLIT 1) or not, newer counts more (KEEP a beat), hands learnt by trying. It never asks which rules are on.   python priceX2.py KEEP SPLIT SHARP"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I, roomsX as R
from infant2 import K,L,D
torch.set_num_threads(2); I.Base.floor=.2; kp,sp,be=float(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); n0=300; n=16*n0; g=torch.Generator().manual_seed(7); w=R.WX(n,g)
w.mix=R.MIX.repeat_interleave(n0,0).bool(); w.wire=torch.where(w.mix[:,2,None],I.PERMS[1+torch.randint(0,23,(n,),generator=g)],torch.arange(K+1)); i=torch.arange(n)
Hx=torch.zeros(n,2*L,D); Hl=torch.ones(n,2*L); Hr=torch.zeros(n,2*L); know=torch.full((n,K+1),-1); hit=torch.zeros(n); tot=0
for t in range(L):
    w.sense(); l=1-2*w.lamp; real=w.look.abs().sum(2)>0; T=2*t; y=torch.zeros(n,K)
    if t: age=t-1-torch.arange(t).repeat_interleave(2); k=(be*(w.look@Hx[:,:T].transpose(1,2)-1)).exp()*kp**age; k=k*(Hl[:,:T]==l[:,None])[:,None] if sp else k; y=(k*Hr[:,None,:T]).sum(2)
    y=y+torch.rand(n,K,generator=g)*1e-6; y[~real]=-9e9; to=y.argmax(1); has=know==to[:,None]; u=((know<0).float()+1e-6)*torch.rand(n,K+1,generator=g); a=torch.where(has.any(1),has.long().argmax(1),u.argmax(1)); r,e,ok,p,_=w.step(a); know[i,a]=e
    ee=e.clamp(max=K-1); got=(e<K)&real[i,ee]; sg=torch.where(w.v[i,ee]>0,1.,-1.)*got; other=real.clone(); other[i,ee]=False; oi=other.long().argmax(1)
    Hr[:,T]=sg; Hr[:,T+1]=-sg; Hx[:,T]=w.look[i,ee]*got[:,None]; Hx[:,T+1]=w.look[i,oi]*got[:,None]; Hl[:,T]=Hl[:,T+1]=l; hit+=(ok&p); tot+=float(p[0])
q=(hit/tot).view(16,n0).mean(1); print(f"keep {kp} split {sp} sharp {be:4.0f}: lived {float(q[~R.HELD].mean()):.2f} held {float(q[R.HELD].mean()):.2f} |",' '.join(f"{''.join(map(str,m))}:{v:.2f}{'*' if h else ''}" for m,v,h in zip(R.MIX.tolist(),q.tolist(),R.HELD.tolist())),flush=True)
