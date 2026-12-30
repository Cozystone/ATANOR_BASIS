"""THE FIRST DAYS (the founder's thought, 12-31 ; the lead's 06:33 ; maker): what early experience, given on purpose, leaves in her.
WORLD     world_led.py: a stay is one day of 100 doings in a new calm land, each day has its lack (dry, hungry, tired, a wound, nothing: a tree).
ARMS      led    the parent leads the body, three doings in ten are her own wriggling
          dice   the same days, all doings by lot
          other  led, but what she sees is another body's day (another lack): nothing she sees follows from her doing
LEARNT    in all three the same and only this: what follows on a doing in the 21 impressions (hand.py's brain and law).  Never "do as the parent did": a led doing counts in the sums as what it is, chosen by another.
TEST      alone, in lands she never saw, dry at daybreak, nothing learnt meanwhile: half the bodies with the wish "as it looks when nothing lacks, not as it looks when dry" (A RULER for asking, read off dice bodies), half with wishes by lot.  How many of 100 bodies drink within the day.
BAR       the lead's, before any look: led at least 2 times dice and other, in two births.  Mine beside it: under the wish at least 2 times what the same brain does under wishes by lot, else it is a habit and not a wish.
python firstdays.py NAME ARM SEED LOOKS(millions)      env PORT GAM LAM K SHARP LR"""
import sys,os,time,json,torch,numpy as np,torch.nn as nn,torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE+'/..',HERE]; from door import DOINGS; from child import canvas,eyeof; from door_fast import Wide; from eye_fast import Look; from recorded import Recorded; from hand import Brain,D,NAMES; from born import impression
E=lambda k,d: type(d)(os.environ.get(k,d)); NAME,ARM,SEED,MIL=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); assert ARM in('led','dice','other'); dev='cuda'; torch.manual_seed(SEED); rng=np.random.default_rng(SEED)
GAM,LAM,LR,T,K,SHARP,MIX,DAY=E('GAM',.95),E('LAM',.9),E('LR',3e-4),50,E('K',3),E('SHARP',2.5),E('MIX',.3),E('DAY',100); d=Wide(E('PORT',8871)); N=d.N; assert N%4==0 and d.k==89 and DAY==100
B=Brain().to(dev); opt=torch.optim.Adam(B.parameters(),lr=LR,eps=1e-5,fused=True,capturable=True); V=eyeof(N,dev,SEED); C=1+K; t0=time.time(); z_=lambda *q,t=torch.float: torch.zeros(*q,dtype=t,device=dev); lot=torch.Generator(device=dev).manual_seed(SEED+77); draw=lambda *k: F.normalize(torch.randn(*k,D,device=dev,generator=lot),dim=-1)
print('FIRST DAYS',sys.argv,f'{sum(p.numel() for p in B.parameters())/1e6:.2f} M links, {N} bodies, looks ahead {GAM}',flush=True)
# what is usual, and the asking ruler: three days of dice, the same for every arm
pic,x,our=d.do(np.full(N,205)); e,at=V.look(canvas(pic,dev)); im,wide=impression(e,None); V.eye.reset(torch.arange(N,device=dev)); I,Q=[],[]
for t in range(3*DAY-1):
    pic,x,our=d.do(rng.integers(43,size=N)); e,at=V.look(canvas(pic,dev)); im,wide=impression(e,wide)
    if t%4==1 and not x.any(): I.append(im); Q.append(torch.from_numpy(our[:,[2,88]].copy()).to(dev))
    if x.any(): V.eye.reset(torch.from_numpy(np.flatnonzero(x)).to(dev))
X,Q=torch.stack(I,1).flatten(0,1),torch.stack(Q,1).flatten(0,1); B.mu.copy_(X.mean(0)); B.sd.copy_(X.std(0).clamp(min=1e-3)); X=((X-B.mu)/B.sd).clamp(-4,4); dry,well=(Q[:,1]==0)&(Q[:,0]<=3),Q[:,1]==4; WISH=F.normalize(X[well].mean(0)-X[dry].mean(0),dim=0); q=X@WISH; lo,hi=q[dry],q[well]; print(f'the wish tells a day without lack from a dry one in {float((hi[torch.randperm(len(hi),device=dev)[:4000]][:,None]>lo[torch.randperm(len(lo),device=dev)[:4000]][None]).float().mean()):.2f} of the pairs ; '+' ; '.join(f'{NAMES[i]} {float(WISH[i]):+.2f}' for i in sorted(range(D),key=lambda i:-abs(float(WISH[i])))[:5]),flush=True); del I,X,Q
ev=z_(T,N,27,16,16,t=torch.half); ats=z_(T,N,2); pa=z_(T,N,t=torch.long); ac=pa.clone(); dn,fr=z_(T,N),z_(T,N); xs_=z_(T,N,D); got,vv,cc=z_(T,N,C,D),z_(T+1,N,C,D),z_(T,N,C); G,zs=z_(T,N,C,D),z_(T,N,C,D)
Z=draw(N,C); eye=Look(V); wide=z_(N,16,16); h=z_(N,B.H); a=torch.full((N,),43,device=dev); fresh=torch.ones(N,device=dev); felt_=z_(N,D); P,O,vnow,wide_q=z_(N,C,43),z_(N,C,43,D),z_(N,C,D),torch.full((),.02,device=dev); h0=h.clone(); m_=z_(N//4,t=torch.long); i_=torch.arange(N,device=dev); e=at=None
@torch.no_grad()
def felt(): im,w=impression(e,wide); wide.copy_(w); felt_.copy_(((im-B.mu)/B.sd).clamp(-4,4))
def thought():
    with torch.autocast(dev,dtype=torch.bfloat16,cache_enabled=False): h_=B.m(B.see(e,at,a),h); o=B.own(h_[:,None].expand(-1,C,-1),Z)
    o=o.float(); return h_.float(),o,(o*Z[:,:,None]).sum(-1)
@torch.no_grad()
def think(): h_,o,q=thought(); h.copy_(h_); wide_q.mul_(.995).add_(.005*q.std(-1).mean()).clamp_(min=1e-4); p=(SHARP*(q-q.mean(-1,keepdim=True))/wide_q).softmax(-1); P.copy_(p); O.copy_(o); vnow.copy_((p[...,None]*o).sum(2))
def mend(m=m_):
    with torch.autocast(dev,dtype=torch.bfloat16):
        x=B.see(ev[:,m].flatten(0,1).float(),ats[:,m].flatten(0,1),pa[:,m].flatten()).view(T,len(m),-1); hh=h0[m]; H_=[]
        for t in range(T):
            if t: hh=hh*fr[t,m][:,None]
            hh=B.m(x[t],hh); H_.append(hh)
        o=B.own(torch.stack(H_)[:,:,None].expand(-1,-1,C,-1),zs[:,m])
    o=o.gather(3,ac[:,m][:,:,None,None,None].expand(-1,-1,C,1,D))[:,:,:,0].float(); L=(((o-G[:,m])**2).mean((2,3))*(1-dn[:,m])).mean(); opt.zero_grad(set_to_none=True); (L*10).backward(); nn.utils.clip_grad_norm_(B.parameters(),.5); opt.step()
def daybreak(code):      # a new day for every body, the eye and the head empty
    global e,at
    pic,_,our=d.do(np.full(N,code)); V.eye.reset(torch.arange(N,device=dev))
    if e is None: e,at=eye.take(torch.from_numpy(np.array(pic)),*V.look(canvas(pic,dev)))
    else: eye.reborn(torch.arange(N,device=dev)); eye.go(d.pin)
    h.zero_(); a.fill_(43); fresh.fill_(1.); wide.copy_(impression(e,None)[1]); return our.copy()
@torch.no_grad()
def test():
    keep=Z.clone(); half=np.arange(N)%2==0; h_=torch.from_numpy(half).to(dev); Z[h_,0]=WISH; Z[~h_,0]=draw(int((~half).sum())); wq=float(wide_q); old=daybreak(200); drank,sips,first=np.zeros(N,bool),np.zeros(N),np.full(N,DAY); acts=np.zeros((2,43))
    for t in range(DAY-1):
        think(); a.copy_(torch.multinomial(P[:,0],1)[:,0]); act=a.cpu().numpy(); _,x,our=d.do(act); eye.go(d.pin); up=(our[:,2]>old[:,2])&(x==0)&(t>0); first=np.where(up&~drank,t,first); drank|=up; sips+=up; old=our.copy(); [np.add.at(acts[j],act[g_],1) for j,g_ in enumerate((half,~half))]
    Z.copy_(keep); wide_q.fill_(wq); out=[]
    for j,g_ in enumerate((half,~half)): p=acts[j]/acts[j].sum(); out.append(dict(drank=float(drank[g_].mean()),n=int(g_.sum()),sips=float(sips[g_].mean()),first=float(np.median(first[g_&drank])) if (g_&drank).any() else -1,open=float(np.exp(-(p*np.log(p+1e-12)).sum())),top=' '.join(f'{DOINGS[i]}:{p[i]:.2f}' for i in np.argsort(-p)[:5])))
    return out
LOG=[]; n=0; ask=[.25,.5,1.,1.5,2.,3.,4.]; ask=[q for q in ask if q<=MIL]; far=1+5*(N//10); W=[]
def say():
    A_=[test() for _ in range(3)]; A=[{k:(np.mean([q[j][k] for q in A_]) if k!='top' else A_[0][j][k]) for k in A_[0][j]} for j in range(2)]; LOG.append((n,A)); json.dump(LOG,open(f'{HERE}/firstdays_{NAME}.json','w')); g=torch.stack(W).mean(0).tolist() if W else [0,1]; W.clear()
    print(f'{n/1e6:5.2f} M {time.time()-t0:4.0f}s | guess off {g[0]**.5:.3f} of {g[1]**.5:.3f} | '+' | '.join(f"{nm}: {100*q['drank']:.1f} of 100 drink ({3*q['n']:.0f} bodies), sips {q['sips']:.2f}, first at {q['first']:.0f}, open {q['open']:.0f}: {q['top']}" for nm,q in zip(('WISHED','by lot'),A)),flush=True)
daybreak(205); felt(); felt,think,mend=Recorded(felt),Recorded(think),Recorded(mend); say(); daybreak(205)
while ask:
    h0.copy_(h)
    for t in range(T):
        pa[t]=a; think(); ev[t]=e; ats[t]=at; fr[t]=fresh; zs[t]=Z; _,x,our=d.do(rng.integers(43,size=N) if ARM=='dice' else np.full(N,99)); eye.go(d.pin); felt(); made,want=our[:,86].astype(np.int64),our[:,87].astype(np.int64); mu=np.full(N,1/43) if ARM=='dice' else np.where(want<0,1/43,(1-MIX)*(made==want)+MIX/43)      # mu: how likely this doing was, whoever chose it
        if ARM=='other': made,mu=np.roll(made,far),np.roll(mu,far)
        go=torch.from_numpy(made).to(dev); a.copy_(go); ac[t]=go; got[t]=O[i_,:,go]; vv[t]=vnow; cc[t]=LAM*(P[i_,:,go]/torch.from_numpy(mu).to(dev).float()[:,None]).clamp(max=1.); gone=x>0; dn[t]=torch.from_numpy(gone.astype(np.float32)).to(dev); xs_[t]=felt_; n+=N; fresh=torch.from_numpy((~gone).astype(np.float32)).to(dev)
        if gone.any(): i=torch.from_numpy(np.flatnonzero(gone)).to(dev); h[i]=0; a[i]=43; eye.reborn(i)
    with torch.no_grad(): _,o,q=thought(); vv[T]=((SHARP*(q-q.mean(-1,keepdim=True))/wide_q).softmax(-1)[...,None]*o).sum(2); g=torch.zeros_like(vnow)
    for t in reversed(range(T)): y=vv[t+1]+(cc[t+1][...,None]*(g-got[t+1]) if t<T-1 else 0); go=(1-dn[t])[:,None,None]; g=go*((1-GAM)*xs_[t][:,None]+GAM*y)+(1-go)*got[t]; G[t]=g
    W.append(torch.stack([((G-got)**2).mean(),(G**2).mean()]))
    for ep in range(3):
        for m in torch.randperm(N,device=dev).chunk(4): m_.copy_(m); mend()
    Z.copy_(draw(N,C))
    if n>=ask[0]*1e6: ask.pop(0); say(); daybreak(205)
torch.save(dict(brain=B.state_dict(),H=B.H,n=n,log=LOG,argv=sys.argv,wide_q=float(wide_q),WISH=WISH),f'{HERE}/firstdays_{NAME}.pt'); print('END',flush=True)
