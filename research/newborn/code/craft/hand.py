"""A HAND THAT LEARNS WHAT A DOING BRINGS (na 12-31 04:41 ; maker).  PPO teaches from one body's doing only how to please that body's arrow.  Here she learns, for every doing, WHAT IT BRINGS in all 21 impressions over the next while (no liking in it), and the arrow only chooses: the doing whose 21 numbers lie best along z.  So what one body does teaches for every arrow, also for those not yet born.
KIN       successor features (Barreto 2017), for many wishes at once (Borsa 2018), many steps at once under another's hand (Retrace, Munos 2016).  The thought is not new.
LEARNT    own(s,doing,z): the 21 impressions to come, meant over about 1/(1-GAM) doings, if she goes on after z.  Each remembered moment is asked with the body's own arrow and K arrows drawn by lot.
HAND      doing by lot, the likelier the better it lies along z ; how sharp: SHARP, in units of how much the doings differ at all.
DEATH     as in born.py: teaches nothing, the trace is cut there, the last doing left out.
ASKED     THE CEILING, before any birth: can this learner live on what it learns, if its liking is the best there is ?  One brain ; every other seat is born with the BEST arrow (A RULER, never part of her: the straight line from the 21 impressions to "less in need", read off dice bodies by the world's own numbers), the rest with arrows by lot.  Nothing is chosen by death.
BAR       written 12-31 06:12, before the first look: in the last tenth of 5 M doings the best-arrow seats live over 475 (a habit with its eyes shut), and sip at least 3 times as often as the by-lot seats of the same brain.  Under 400: this form falls.
python hand.py NAME SEED DOINGS(millions)      env PORT GAM LAM K SHARP LR SAY"""
import sys,os,time,json,torch,numpy as np,torch.nn as nn,torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE+'/..',HERE]; from door import *; from child import canvas,eyeof; from door_fast import Wide; from eye_fast import Look; from recorded import Recorded; from born import Brain as Old,D,NAMES,impression,unit
class Brain(Old):      # the same eye, the same memory ; other last links
    def __init__(s,H=512,A=43):
        super().__init__(H,A); del s.pi,s.v; s.A=A; s.o=nn.Linear(H,(A+1)*D)
        with torch.no_grad(): s.o.weight.mul_(.1); s.o.bias.zero_()
    def own(s,h,z): k,b=s.l(z*4.6).chunk(2,-1); y=s.n2(h)*(1+k)+b; y=y+F.silu(s.f(y)); o=s.o(y).unflatten(-1,(s.A+1,D)); a=o[...,:s.A,:]; return o[...,s.A:,:]+a-a.mean(-2,keepdim=True)      # ..., doings, 21
if __name__=='__main__':
    E=lambda k,d: type(d)(os.environ.get(k,d)); NAME,SEED,MIL=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); dev='cuda'; torch.manual_seed(SEED); rng=np.random.default_rng(SEED); GAM,LAM,LR,T,K,SHARP=E('GAM',.95),E('LAM',.9),E('LR',3e-4),E('T',64),E('K',3),E('SHARP',2.5)
    d=Wide(E('PORT',8812)); N=d.N; pic,_,our=d.now; B=Brain().to(dev); opt=torch.optim.Adam(B.parameters(),lr=LR,eps=1e-5,fused=True,capturable=True); V=eyeof(N,dev,SEED); t0=time.time(); n=said=0; LOG=[]; assert N%4==0
    lot=torch.Generator(device=dev).manual_seed(SEED+77); draw=lambda *k: F.normalize(torch.randn(*k,D,device=dev,generator=lot),dim=-1); Z=draw(N,1+K); fresh_note=lambda: dict(life=[[],[]],n=[0,0],sip=[0,0],meal=[0,0],zz=[0,0],acts=np.zeros((2,43)),joy=[],off=[],size=[]); W=fresh_note()      # Z[:,0] the body's own arrow, the rest by lot, new ones every 64 doings
    print('HAND',sys.argv,f'{sum(p.numel() for p in B.parameters())/1e6:.2f} M links, {N} bodies, looks ahead {GAM}, {K} other arrows a moment, sharp {SHARP}',flush=True)
    e,at=V.look(canvas(pic,dev)); im,wide=impression(e,None); I,Y=[],[]; z_=lambda *q,t=torch.float: torch.zeros(*q,dtype=t,device=dev)
    for t in range(E('WARM',320)):      # what is usual, and for the ruler what lack looks like: a whole life of dice
        pic,x,our=d.do(rng.integers(43,size=N)); e,at=V.look(canvas(pic,dev)); im,wide=impression(e,wide)
        if t%4==0: I.append(im); Y.append(torch.from_numpy((our[:,1:4].clip(0,5)/5).mean(1).astype(np.float32)).to(dev))
        if x.any(): V.eye.reset(torch.from_numpy(np.flatnonzero(x)).to(dev))
    X,Y=torch.stack(I,1),torch.stack(Y,1); B.mu.copy_(X.flatten(0,1).mean(0)); B.sd.copy_(X.flatten(0,1).std(0).clamp(min=1e-3)); X=((X-B.mu)/B.sd).clamp(-4,4); c=N//2; M_=X[:c].flatten(0,1).double(); y_=Y[:c].flatten().double(); y_=y_-y_.mean(); w=torch.linalg.solve(M_.T@M_+len(M_)*.01*torch.eye(D,device=dev).double(),M_.T@y_).float(); BEST=F.normalize(w,dim=0); q=(X[c:]@BEST).flatten(); print(f'the ruler: the best arrow and "less in need" go together at {float(torch.corrcoef(torch.stack([q,Y[c:].flatten()]))[0,1]):.2f} on bodies it was not made from ; it likes '+' ; '.join(f'{NAMES[i]} {float(BEST[i]):+.2f}' for i in sorted(range(D),key=lambda i:-abs(float(BEST[i])))[:6]),flush=True); del I,X,M_
    seat=np.arange(N)%2==0; seat_=torch.from_numpy(seat).to(dev); Z[seat_,0]=BEST
    ev=z_(T,N,27,16,16,t=torch.half); ats=z_(T,N,2); pa=z_(T,N,t=torch.long); ac=pa.clone(); dn,fr=z_(T,N),z_(T,N); xs_=z_(T,N,D); C=1+K; got,vv,cc=z_(T,N,C,D),z_(T+1,N,C,D),z_(T,N,C); G,zs=z_(T,N,C,D),z_(T,N,C,D)
    eye=Look(V); e,at=eye.take(torch.from_numpy(pic),e,at); wide=wide.clone(); h=z_(N,B.H); a=torch.full((N,),43,device=dev); fresh=torch.ones(N,device=dev); felt_=z_(N,D); P,O,vnow,wide_q=z_(N,C,43),z_(N,C,43,D),z_(N,C,D),torch.full((),.02,device=dev); h0=h.clone(); m_=z_(N//4,t=torch.long); err=z_(()); i_=torch.arange(N,device=dev)
    @torch.no_grad()
    def felt(): im,w=impression(e,wide); wide.copy_(w); felt_.copy_(((im-B.mu)/B.sd).clamp(-4,4))
    @torch.no_grad()
    def thought():
        with torch.autocast(dev,dtype=torch.bfloat16,cache_enabled=False): h_=B.m(B.see(e,at,a),h); o=B.own(h_[:,None].expand(-1,C,-1),Z)
        o=o.float(); q=(o*Z[:,:,None]).sum(-1); return h_.float(),o,q
    @torch.no_grad()
    def think(): h_,o,q=thought(); h.copy_(h_); wide_q.mul_(.995).add_(.005*q[:,0].std(-1).mean()).clamp_(min=1e-4); p=(SHARP*(q-q.mean(-1,keepdim=True))/wide_q).softmax(-1); P.copy_(p); O.copy_(o); vnow.copy_((p[...,None]*o).sum(2))
    def mend(m=m_):
        with torch.autocast(dev,dtype=torch.bfloat16):
            x=B.see(ev[:,m].flatten(0,1).float(),ats[:,m].flatten(0,1),pa[:,m].flatten()).view(T,len(m),-1); hh=h0[m]; H_=[]
            for t in range(T):
                if t: hh=hh*fr[t,m][:,None]
                hh=B.m(x[t],hh); H_.append(hh)
            o=B.own(torch.stack(H_)[:,:,None].expand(-1,-1,C,-1),zs[:,m])
        o=o.gather(3,ac[:,m][:,:,None,None,None].expand(-1,-1,C,1,D))[:,:,:,0].float(); L=(((o-G[:,m])**2).mean((2,3))*(1-dn[:,m])).mean(); opt.zero_grad(set_to_none=True); (L*10).backward(); nn.utils.clip_grad_norm_(B.parameters(),.5); opt.step(); err.add_(L.detach())
    felt,think,mend=Recorded(felt),Recorded(think),Recorded(mend)
    old=our.copy()
    while n<MIL*1e6:
        h0.copy_(h)
        for t in range(T):
            pa[t]=a; think(); ev[t]=e; ats[t]=at; fr[t]=fresh; zs[t]=Z; p=P[:,0]; go=torch.multinomial(p,1)[:,0]; a.copy_(go); ac[t]=go; got[t]=O[i_,:,go]; vv[t]=vnow; cc[t]=LAM*(P[i_,:,go]/p[i_,go][:,None].clamp(min=1e-6)).clamp(max=1.); act=go.cpu().numpy(); pic,x,our=d.do(act); eye.go(d.pin); felt(); gone=x>0; dn[t]=torch.from_numpy(gone.astype(np.float32)).to(dev); xs_[t]=felt_; n+=N; ok=~gone; su,me,zz=(our[:,2]>old[:,2])&ok,(our[:,1]>old[:,1])&ok,our[:,5]>0; W['joy'].append(torch.stack([(felt_*Z[:,0]).sum(1)[g_].mean() for g_ in(seat_,~seat_)]))
            for k,g_ in enumerate((seat,~seat)): W['n'][k]+=int(g_.sum()); W['sip'][k]+=int(su[g_].sum()); W['meal'][k]+=int(me[g_].sum()); W['zz'][k]+=int(zz[g_].sum()); W['acts'][k]+=np.bincount(act[g_],minlength=43); W['life'][k]+=our[gone&g_,7].tolist()
            old=our.copy(); old[gone,1:4]=9; fresh=torch.from_numpy((~gone).astype(np.float32)).to(dev)
            if gone.any(): w=np.flatnonzero(gone); i=torch.from_numpy(w).to(dev); h[i]=0; a[i]=43; eye.reborn(i); Z[i,0]=torch.where(seat_[i][:,None],BEST,draw(len(w)))
        _,o,q=thought(); vv[T]=((SHARP*(q-q.mean(-1,keepdim=True))/wide_q).softmax(-1)[...,None]*o).sum(2); g=torch.zeros_like(vnow)
        for t in reversed(range(T)): y=vv[t+1]+(cc[t+1][...,None]*(g-got[t+1]) if t<T-1 else 0); go=(1-dn[t])[:,None,None]; g=go*((1-GAM)*xs_[t][:,None]+GAM*y)+(1-go)*got[t]; G[t]=g
        W['off'].append(((G-got)**2).mean()); W['size'].append((G**2).mean()); err.zero_()
        for ep in range(3):
            for m in torch.randperm(N,device=dev).chunk(4): m_.copy_(m); mend()
        Z[:,1:]=draw(N,K)
        if n-said>=E('SAY',500000):
            said=n; f=lambda k: torch.stack(W[k]).float().mean(0); jo=f('joy').tolist(); row=[n]
            print(f"{n/1e6:6.2f} M {time.time()-t0:5.0f}s | guess off {float(f('off'))**.5:.3f} of {float(f('size'))**.5:.3f} | doings differ by {float(wide_q):.4f}",flush=True)
            for k,nm in enumerate(('best arrow','by lot')):
                pr=W['acts'][k]/W['acts'][k].sum(); top=np.argsort(-pr)[:7]; L_=np.array(W['life'][k] or [0]); m=W['n'][k]/1e3; row.append([float(L_.mean()),len(W['life'][k]),W['sip'][k]/m,W['meal'][k]/m,W['zz'][k]/m/1e3,jo[k]]); print(f"   {nm:10s} lives {L_.mean():4.0f} ({len(W['life'][k])} dead, 1 in 10 over {np.quantile(L_,.9):.0f}, longest {L_.max():.0f}) | in 1,000 doings: sips {W['sip'][k]/m:.2f} meals {W['meal'][k]/m:.2f} asleep {W['zz'][k]/m/1e3:.2f} | gets what it likes {jo[k]:+.3f} | hand open {np.exp(-(pr*np.log(pr+1e-12)).sum()):.0f} of 43: "+' '.join(f"{DOINGS[i]}:{pr[i]:.2f}" for i in top),flush=True)
            LOG.append(row); json.dump(LOG,open(f'{HERE}/hand_{NAME}.json','w')); W=fresh_note()
    torch.save(dict(brain=B.state_dict(),H=B.H,n=n,log=LOG,argv=sys.argv,wide_q=float(wide_q),BEST=BEST),f'{HERE}/hand_{NAME}.pt'); print('END',flush=True)
