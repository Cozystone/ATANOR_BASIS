"""What are the mixed rooms worth? Hand-made players, right after beat 24, nobody starves.   python priceX.py WHO
WHO: answer | full (keeps eight guesses about the rules and follows the one that has erred least; learns its hands) | told (is told which pieces are on) | LFWM as 0/1 digits: look flip hand lamp, one fixed belief about the rules in every life"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I, roomsX as R
from infant2 import K,L,D
torch.set_num_threads(3); I.Base.floor=.2; who=sys.argv[1]; n0=300; n=16*n0; g=torch.Generator().manual_seed(7); w=R.WX(n,g); 
w.mix=R.MIX.repeat_interleave(n0,0).bool(); w.wire=torch.where(w.mix[:,2,None],w.wire,torch.arange(K+1)); w.wire=torch.where(w.mix[:,2,None]&(w.wire==torch.arange(K+1)).all(1)[:,None],I.PERMS[1+torch.randint(0,23,(n,),generator=g)],w.wire); i=torch.arange(n)
Hx=torch.zeros(n,2*L,D); Hl=torch.ones(n,2*L); Hr=torch.zeros(8,n,2*L); s=torch.ones(8,n); err=torch.zeros(8,n); know=torch.full((n,K+1),-1); hit=torch.zeros(n); tot=0
B=[(a,b,c) for a in (0,1) for b in (0,1) for c in (0,1)]      # look, flip, lamp
def score(j,x,l,T):
    a,b,c=B[j]; r=Hr[j,:,:T]*(Hl[:,:T] if c else 1); X=Hx[:,:T]
    if a: q=torch.linalg.solve(X.transpose(1,2)@X+.1*torch.eye(D),(X*r[:,:,None]).sum(1)[:,:,None])[:,:,0]; y=(x*q[:,None]).sum(2)
    else: k=(20*(x@X.transpose(1,2)-1)).exp(); y=(k*r[:,None]).sum(2)
    return y*(l[:,None] if c else 1)*(s[j][:,None] if b else 1)
for t in range(L):
    w.sense(); l=1-2*w.lamp; real=w.look.abs().sum(2)>0
    if who=='answer': a=(w.wire==w.best[:,None]).long().argmax(1); r,e,ok,p,_=w.step(a)
    else:
        S=torch.stack([score(j,w.look,l,2*t) if t else torch.zeros(n,K) for j in range(8)])
        if who=='full': m=(err+torch.arange(8)[:,None]*1e-3).argmin(0)
        elif who=='told': m=w.mix[:,0]*4+w.mix[:,1]*2+w.mix[:,3]
        else: m=torch.full((n,),int(who[0])*4+int(who[1])*2+int(who[3]))
        y=S[m,i]+torch.rand(n,K,generator=g)*1e-3; y[~real]=-9; to=y.argmax(1)
        if who in('full','told') or who[2]=='1':
            hand=torch.ones(n,dtype=torch.bool) if who!='told' else w.mix[:,2]; has=(know==to[:,None]); free=(know<0).float(); u=(free+1e-6)*torch.rand(n,K+1,generator=g); a=torch.where(has.any(1),has.long().argmax(1),u.argmax(1)); a=torch.where(hand,a,to)
        else: a=to
        r,e,ok,p,_=w.step(a); know[i,a]=e
        got=e<K; ee=e.clamp(max=K-1); got&=real[i,ee]; sg=torch.where(w.v[i,ee]>0,1.,-1.)*got; y=S[:,i,ee]; other=real.clone(); other[i,ee]=False; oi=other.long().argmax(1)
        wrong=(torch.sign(y)!=sg)&(y.abs()>.2)&got; err=err*.9+((torch.sign(y)!=sg)&got&(y.abs()>0))*1.
        for j in range(8):
            if B[j][1]: s[j]=torch.where(wrong[j],-s[j],s[j])
            f=s[j] if B[j][1] else 1.; Hr[j,:,2*t]=sg*f; Hr[j,:,2*t+1]=-sg*f
        Hx[:,2*t]=w.look[i,ee]*got[:,None]; Hx[:,2*t+1]=w.look[i,oi]*got[:,None]; Hl[:,2*t]=l; Hl[:,2*t+1]=l
    hit+=(ok&p); tot+=float(p[0])
q=(hit/tot).view(16,n0).mean(1); print(f"{who:6s} lived {float(q[~R.HELD].mean()):.2f} held {float(q[R.HELD].mean()):.2f} |",' '.join(f"{''.join(map(str,m))}:{v:.2f}{'*' if h else ''}" for m,v,h in zip(R.MIX.tolist(),q.tolist(),R.HELD.tolist())),flush=True)
