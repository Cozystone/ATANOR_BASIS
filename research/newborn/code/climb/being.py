"""One small brain, many lives at once, none ever begun anew.  One law: from its own life it learns WHICH LATER LOOK BELONGS TO THIS MOMENT AND THIS DOING (contrastive foresight ; Oord 2018, Eysenbach 2022).  No points from anywhere.
To want = to call up a look from its own life and take the doing after which that look is likeliest.
WANT  dice   no wanting, doings by lot (nothing is learnt from it but the brain may look on)
      lot    a moment of its own life by lot
      odd    a moment that was hard to foresee when it came (what startled is kept in mind longer)
      lean   among such moments the one it foresees BETTER today than its slow copy did yesterday
      grow   it feels its own growing (how much better it foresees a moment of its life today than yesterday) and calls up THAT: "a moment that made me grow".  Learnt by the same law as any look.
             (Family, no news: compression progress, Schmidhuber 1991/2010 ; gamma-Progress, Kim 2020 ; here as a thing to call up instead of points)
      both   half of the wishes grow, half odd
SELF    share of wishes for a look it never had, put together from two it had (na, after Liu 2024 and 2510.14129)
STIR  loud at birth, fades with FADE pushes, then nothing.
python being.py NAME WANT SEED PUSHES       env N HINT NOISE BETA HOLD LAST"""
import torch,sys,time,os,math,copy,json,torch.nn as nn,torch.nn.functional as F
from place import Place
E=lambda k,d: type(d)(os.environ.get(k,d)); NAME,WANT,SEED,PUSH=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); dev='cuda'; torch.manual_seed(SEED)
N,HINT,NOISE,BETA,HOLD,LAST=E('N',512),E('HINT',0.),E('NOISE',0),E('BETA',3.),E('HOLD',40),E('LAST',3000); ROLL,MEM,BAT,K,GAM,FADE,LR,SLOW,H=E('ROLL',16),E('MEM',2048),E('BAT',1024),E('K',4),E('GAM',.9),E('FADE',3000),E('LR',3e-4),E('SLOW',.002),E('H',512)
class Res(nn.Module):
    def __init__(s,h): super().__init__(); s.n=nn.LayerNorm(h); s.a=nn.Linear(h,2*h); s.b=nn.Linear(2*h,h); nn.init.zeros_(s.b.weight)
    def forward(s,x): return x+s.b(F.silu(s.a(s.n(x))))
class Brain(nn.Module):
    def __init__(s,D,T,h=H,e=64): super().__init__(); s.D,s.T=D,T; s.look=nn.Sequential(nn.Linear(D+1,128),nn.SiLU(),nn.Linear(128,64)); s.i=nn.Linear(64*T,h); s.m=nn.Sequential(Res(h),Res(h),Res(h),nn.LayerNorm(h)); s.o=nn.Linear(h,5*e); s.w=nn.Sequential(nn.Linear(64,h),Res(h),nn.LayerNorm(h),nn.Linear(h,e)); s.e=e; s.k=nn.Parameter(torch.tensor(0.)); s.growing=nn.Parameter(torch.randn(e)*.1)
    def now(s,x): return s.o(s.m(s.i(s.look(x.view(-1,s.T,s.D+1)).flatten(1)))).view(-1,5,s.e)      # for each of its five doings a point: what this moment leads to if I do that
    def called(s,g): return s.w(s.look(torch.cat([g,torch.ones_like(g[:,:1])],1)))      # the same eye for a look that is only called up
    def fits(s,a,b): return -torch.cdist(a,b)*s.k.exp()      # how well later looks belong to moments
P=Place(N,seed=E('WORLD',SEED),hint=HINT,last=LAST,noise=bool(NOISE),dev=dev,shuffled=bool(E('SHUF',0))); D=P.D; x=P.see(); T=x.shape[1]//(D+1); B=Brain(D,T).to(dev); OLD=copy.deepcopy(B).requires_grad_(False); opt=torch.optim.AdamW(B.parameters(),LR,weight_decay=E('WD',0.))
X=torch.zeros(N,MEM,x.shape[1],device=dev,dtype=torch.half); A=torch.zeros(N,MEM,dtype=torch.long,device=dev); W=torch.zeros(N,MEM,device=dev); I=torch.arange(N,device=dev); t=0; TELL=E('TELL',0); GD=torch.full((N,MEM),-1,dtype=torch.long,device=dev)      # GD: which grade lay there, for us who look on, never for it
GR=torch.zeros(N,MEM,device=dev); goal=torch.zeros(N,D,device=dev); wg=torch.zeros(N,dtype=torch.bool,device=dev); SELF,GG=E('SELF',0.),E('GG',.97); left=torch.zeros(N,dtype=torch.long,device=dev); got=torch.zeros((),device=dev); tried=torch.zeros((),device=dev); made=torch.zeros(P.top+1,device=dev); best=torch.zeros(2,device=dev); t0=time.time(); LOG=[]; mark=max(1,PUSH//E('READS',40))
print('CLIMB',sys.argv,f'{sum(p.numel() for p in B.parameters())/1e6:.2f} M links, {N} lives, hint {HINT}, noise {NOISE}, remembers {MEM} doings of each life',flush=True)
def moments(m,by=None):      # moments of its own life at which something lay under the hand: by lot, or the oftener the more they startled, or made it grow
    full=min(t,MEM); w=((X[:,:full,D]>0).float() if by is None else by[:,:full]).flatten().double().cumsum(0); j=torch.searchsorted(w,torch.rand(m,device=dev,dtype=torch.double)*w[-1].clamp(min=1e-9)).clamp(max=N*full-1); return j//full,j%full
def before(n,k,gam):      # a moment of the same life some doings earlier
    back=1+torch.empty(len(n),device=dev).exponential_(-math.log(gam)).long().clamp(max=200); age=(k-t%MEM)%MEM if t>=MEM else k; ok=age>=back; return n[ok],k[ok],(k[ok]-back[ok])%MEM
def tell():
    d=GD; a=torch.roll(A,1,1); out=[]
    for name,m in [(f'grade {g} {w}',(d==g)&z) for g in range(6) for w,z in (('by use',a==3),('else',a!=3))]: out.append(f'{name}: {int(m.sum())} moments, startle {float(W[m].mean()) if m.any() else 0:.2f}, grew {float(GR[m].mean()) if m.any() else 0:.3f} ({100*float(GR[m].sum()/GR.sum().clamp(min=1e-9)):.0f}%)')
    print('        '+' | '.join(out),flush=True)
    with torch.no_grad():
        q_=B.now(x); v=B.fits(q_.flatten(0,1),B.growing[None]).view(-1,5); g,k=P.gr[P.i,P.p],P.ki[P.i,P.p]; can=(P.hg==0)&(g>=1); right=can&(P.right[g.clamp(min=0),k]==P.hk)
        for name,m in (('raw in hand, a thing of grade 1+ here, RIGHT stuff',right),('same, WRONG stuff',can&~right),('all',can|~can)): print(f'        {name}: {int(m.sum())} lives ; pull of left, right, take, use, rest: '+' '.join(f'{z:+.2f}' for z in (v-v.mean(1,keepdim=True))[m].mean(0).tolist()),flush=True)
for u in range(PUSH):
    stir=max(0.,1-u/FADE)*.9 if FADE else 0.
    with torch.no_grad():
        ready=WANT!='dice' and t>=64
        if ready: n,k=moments(256,None if WANT=='lot' else W); C=X[n,k,:D].float(); C2=(C[torch.randperm(256,device=dev)]+C)*.5**.5
        for _ in range(ROLL):
            q=B.now(x); lay=x[:,D]>0; hit=(goal-x[:,:D]).abs().sum(1)<.1; got+=(hit&(left>0)).sum(); need=(left<=0)|hit; tried+=need.sum()
            if ready and need.any():
                if WANT=='lean': V=B.fits(q[need].flatten(0,1),B.called(C)).view(-1,5,256).amax(1); q0=OLD.now(x[need]); V0=OLD.fits(q0.flatten(0,1),OLD.called(C)).view(-1,5,256).amax(1); z=(V.log_softmax(1)-V0.log_softmax(1))*E('PULL',4.); j=torch.multinomial(z.softmax(1),1)[:,0]
                else: j=torch.randint(256,(int(need.sum()),),device=dev)
                goal[need]=torch.where(torch.rand(len(j),1,device=dev)<SELF,C2[j],C[j]); left[need]=HOLD; wg[need]=torch.rand(len(j),device=dev)<{'grow':1.,'both':.5}.get(WANT,0.)
            pr=(-(q-torch.where(wg[:,None],B.growing[None],B.called(goal))[:,None]).norm(dim=-1)*B.k.exp()*BETA).softmax(1) if ready else torch.full((N,5),.2,device=dev); pr=(1-stir)*pr+stir*.2; a=torch.multinomial(pr,1)[:,0]
            m=t%MEM; X[:,m]=x.half(); A[:,m]=a; left-=1; P.do(a); y=P.see(); g=y[:,:D]; there=y[:,D]>0
            w=-B.fits(q[I,a],B.called(g)).log_softmax(1).diagonal(); m1=(t+1)%MEM; W[:,m1]=torch.where(there,w.clamp(0,12),0.); GR[:,m1]=0.; GD[:,m1]=P.gr[P.i,P.p]; ok=P.made>=0; made.index_add_(0,P.made[ok],torch.ones(int(ok.sum()),device=dev)); b=P.best().float(); best+=torch.stack([b.mean(),torch.quantile(b,.9)]); x=y; t+=1
    if t<256: continue
    for _ in range(K):
        q3=BAT//4; ev=[moments(q3),moments(q3),moments(q3,W),moments(q3,GR if WANT in('grow','both') else W)]; n,k=[torch.cat(z) for z in zip(*ev)]; n1,k1,j1=before(n,k,GAM); ar=torch.arange(len(n1),device=dev)
        g=X[n1,k1,:D].float(); f=B.fits(B.now(X[n1,j1].float())[ar,A[n1,j1]],B.called(g)); same=torch.cdist(g,g)<1e-1; same.fill_diagonal_(False); f=f.masked_fill(same,-1e4); L=(F.cross_entropy(f,ar)+F.cross_entropy(f.T,ar))/2+.01*(f.logsumexp(1)**2).mean()
        with torch.no_grad():      # how well does it foresee these moments from the doing just before: today, and yesterday's self.  What is known startles no more ; what got better made it grow
            age=(k-t%MEM)%MEM if t>=MEM else k; ok=age>=1; n2,k2=n[ok],k[ok]; j2=(k2-1)%MEM; a2=A[n2,j2]; g=X[n2,k2,:D].float(); r=torch.arange(len(n2),device=dev); s2=X[n2,j2].float(); same=torch.cdist(g,g)<1e-1; same.fill_diagonal_(False); ce=[F.cross_entropy(b_.fits(b_.now(s2)[r,a2],b_.called(g)).masked_fill(same,-1e4),r,reduction='none') for b_ in (B,OLD)]; W[n2,k2]=ce[0].clamp(0,12)+.02; GR[n2,k2]=(ce[1]-ce[0]-E('DULL',.3)).clamp(0,8)
        if WANT in('grow','both') and GR.sum()>1:
            n3,_,j3=before(*moments(256,GR),GG); n4,k4=torch.randint(N,(768,),device=dev),torch.randint(min(t-1,MEM),(768,),device=dev); z=B.now(X[torch.cat([n3,n4]),torch.cat([j3,k4])].float()); z=z[torch.arange(len(z),device=dev),A[torch.cat([n3,n4]),torch.cat([j3,k4])]]; v=B.fits(z,B.growing[None])[:,0]; c=len(n3); L=L-(v[:c]-torch.logaddexp(v[:c],v[c:].logsumexp(0))).mean()
        opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(B.parameters(),1.); opt.step()
        with torch.no_grad(): [p.lerp_(q_,SLOW) for p,q_ in zip(OLD.parameters(),B.parameters())]
    if u%mark==mark-1:
        c=made.tolist(); top=max([i for i,v in enumerate(c) if v>=100],default=0); hi=max([i for i,v in enumerate(c) if v>0],default=0); r=dict(push=u+1,doings=(u+1)*ROLL*N,hours=(u+1)*ROLL/5/3600,mean=float(best[0])/(mark*ROLL),p90=float(best[1])/(mark*ROLL),front=top,highest=hi,got=float(got/tried.clamp(min=1)),stir=stir,loss=float(L.detach())); LOG.append(r); print(f"{u+1:6d} {time.time()-t0:5.0f}s | each life {r['hours']:.1f} h | at hand {r['mean']:.2f} (best tenth {r['p90']:.1f}) | grade made 100 times lately {top}, highest {hi} | wanted and got {r['got']:.2f} | stir {stir:.2f} loss {r['loss']:.2f}",flush=True); tell() if TELL else None; made.zero_(); best.zero_(); got.zero_(); tried.zero_()
json.dump(LOG,open(f'log_{NAME}.json','w')); torch.save({'brain':B.state_dict(),'old':OLD.state_dict(),'env':dict(os.environ.items()) and {k:os.environ[k] for k in ('N','HINT','NOISE','BETA','HOLD','LAST') if k in os.environ},'argv':sys.argv},f'being_{NAME}.pt'); print('GB',round(torch.cuda.max_memory_allocated()/1e9,1),'END',flush=True)
