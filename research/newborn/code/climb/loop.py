"""THE LOOP.  One small brain, a few bodies, one life never begun anew.  No points anywhere: only birth and death, inside the one child.
 A WISH is a look it has once brought about, and what it grew out of (its road).  Many live in it, the body serves one at a time.
 1 BIRTH     a look comes under the hand that is unfamiliar: a wish is born, child of the wish the body last stood on
 2 VIABLE    a newborn must be brought about again WHEN WISHED, twice, from a bench where it does not lie, before it is AGE mends old ; or it dies          (noise dies here)
 3 FERTILE   there is room for CAP wishes: when a newborn proves viable and there is none left, the one that has gone longest without a child leaves                 (rest and repeating die here)
             (first form: every serving wore a wish.  na showed on a written creature that this kills all of them for ever)
 4 RESTLESS  the longer no child has proved viable, the oftener it roams instead of serving a wish ; nobody sets this from outside, and it never shakes the hand on its way to a wish (it did in the first form: a vicious circle)
 6 ROAD      a child remembers what it was made out of ; on the way to a wish the body begins from the highest thing of that road it sees
 5 VARIATION when a wish is reached the body goes on from there, stirring with doings and with whole things it can already do
 The doing beneath: which later look belongs to this moment and this doing, learnt one doing at a time, the rest of the road from its own foresight when it wants that look (na's td_try "own" ; Eysenbach 2020, Zheng 2023).
 Familiar: a small gear that has to call to mind a fixed odd echo of each look ; it can for what it has lived often, for nothing else (Burda 2018).  Startling events are dreamt more.
GIVEN by us, not emergent: 1 to 6, half of the wishing goes to the youngest, the dreaming of what startled, the best-first choice of doings.  Kept beside the links, not in them: the list of wishes (bounded).
Family: minimal criterion coevolution (Brant, Stanley 2017), Go-Explore, goal populations (IMGEP), neural Darwinism.
python loop.py NAME FORM SEED STEPS     FORM loop | lot (wishes by lot from its own past, no births, no deaths) | dice       env N CAP(9999: none ever leaves) TEST(0: newborn lives at once) REST(0: never restless) SHUF NOISE WORLD"""
import torch,sys,time,os,math,copy,json,random,torch.nn as nn,torch.nn.functional as F
from law import Law
E=lambda k,d: type(d)(os.environ.get(k,d)); NAME,FORM,SEED,STEPS=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); dev=E('DEV','cuda'); torch.manual_seed(SEED); random.seed(SEED); torch.set_num_threads(4)
N,H,Bn,MEM,GAM,LR,SLOW,HOLD,BEY,AGE,WEAR,TEST,REST,CAP,S0,BETA,SEE=E('N',64),E('H',384),E('BAT',512),E('MEM',4096),E('GAM',.92),E('LR',5e-4),E('SLOW',.02),E('HOLD',20),E('BEY',30),E('AGE',4000),E('WEAR',1.),E('TEST',2),E('REST',1),E('CAP',128),E('S0',8.),E('BETA',20.),E('SEE',max(1,STEPS//30)); ROAM,TAU,YOUNG,K=E('ROAM',.5),E('TAU',3000.),E('YOUNG',.5),E('K',1); lastp=0; rung={}
P=Law(N,seed=E('WORLD',SEED),noise=bool(E('NOISE',0)),shuffled=bool(E('SHUF',0)),dev='cpu',top=E('TOP',2000)); D=P.D; x=P.see(); T=x.shape[1]//(D+1); Q=1024
class Res(nn.Module):
    def __init__(s,h): super().__init__(); s.n=nn.LayerNorm(h); s.a=nn.Linear(h,2*h); s.b=nn.Linear(2*h,h); nn.init.zeros_(s.b.weight)
    def forward(s,x): return x+s.b(F.silu(s.a(s.n(x))))
class Brain(nn.Module):
    def __init__(s,h=H,e=64):
        super().__init__(); s.l=nn.Sequential(nn.Linear(D+1,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48)); s.m=nn.Sequential(nn.Linear(48*T,h),Res(h),Res(h),nn.LayerNorm(h),nn.Linear(h,5*e)); s.w=nn.Sequential(nn.Linear(D+1,h),Res(h),nn.LayerNorm(h),nn.Linear(h,e)); s.b=nn.Parameter(torch.tensor(-1.)); s.fam=nn.Sequential(nn.Linear(D,512),nn.SiLU(),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,64))
    def now(s,x): return s.m(s.l(x.view(-1,T,D+1)).flatten(1)).view(len(x),5,-1)
B=Brain().to(dev); O=copy.deepcopy(B).requires_grad_(False); opt=torch.optim.AdamW(B.parameters(),LR,weight_decay=0.); EW=torch.randn(D,64,device=dev)*E('ODD',1.); one=lambda g: torch.cat([g,torch.ones_like(g[:,:1])],1)
def strange(g): return (B.fam(g)-torch.sin(g@EW)).pow(2).mean(1)
X=torch.zeros(N,MEM,x.shape[1],device=dev,dtype=torch.half); A=torch.zeros(N,MEM,dtype=torch.long,device=dev)
# the wishes: 0 none, 1 newborn, 2 alive, 3 dead but on the road of a living one
Lk,Pa,St,Fo,Bo,Hit,Gr=torch.zeros(Q,D),[-1]*Q,torch.zeros(Q,dtype=torch.long),torch.zeros(Q),[0]*Q,[0]*Q,[-1]*Q; Ev=[[] for _ in range(Q)]; ARR=[]
KID=[0]*Q; want,cur,left,fails,bey,base,bt,absent=[-1]*N,[-1]*N,[0]*N,[0]*N,[0]*N,[-1]*N,[-999]*N,[False]*N; Gv=torch.zeros(N,D); seen_=[False]*N; mode=torch.zeros(N,dtype=torch.long)      # mode 0 by lot, 1 after a look
cnt=dict(born=0,proved=0,stillborn=0,worn=0,served=0,failed=0); rows=[]; made=torch.zeros(P.top+1); best=0.; ref=1.; t0=time.time(); LOG=[]; stirsum=0.; u=0; gen=torch.Generator().manual_seed(SEED+7)
print('LOOP',sys.argv,f'{sum(p.numel() for p in B.parameters())/1e6:.2f} M links, {N} bodies',{k:os.environ[k] for k in('N','WEAR','TEST','REST','SHUF','NOISE','WORLD','CAP','BEY','AGE') if k in os.environ},flush=True)
def free():
    z=(St==0).nonzero()[:,0]; return int(z[0]) if len(z) else -1
def bury():      # a dead wish stays only as long as a living one has it on its road
    keep=set()
    for i in (((St==1)|(St==2)).nonzero()[:,0]).tolist():
        j=Pa[i]
        while j>=0 and j not in keep: keep.add(j); j=Pa[j]
    gone=set(i for i in (St==3).nonzero()[:,0].tolist() if i not in keep)
    for i in gone: St[i]=0; Ev[i]=[]
def die(i):
    St[i]=3
    for b in range(N):
        if want[b]==i: want[b]=cur[b]=-1; bey[b]=0; mode[b]=0; left[b]=0
def after(w,c):      # the next one on the road from c up to w
    j=w
    while Pa[j]!=c and Pa[j]>=0: j=Pa[j]
    return j
def road(w):
    o=[w]
    while Pa[o[-1]]>=0: o.append(Pa[o[-1]])
    return o
def begin(b,w,sight):      # from the highest thing of the road that it sees ; else from the bottom of the road
    o=road(w); near=torch.cdist(Lk[o],sight).min(1)[0]<.1; z=near.nonzero()[:,0].tolist(); return o[max(z[0]-1,0)] if z else o[-1]
def tell(b,won):
    c=cur[b]; k=(Gr[c],seen_[b]); a=rung.setdefault(k,[0,0]); a[0]+=won; a[1]+=1
def aim(b,c,hold,sight): seen_[b]=Pa[c]>=0 and bool(torch.cdist(Lk[Pa[c]][None],sight).min()<.1); cur[b]=c; Gv[b]=Lk[c]; mode[b]=1; left[b]=hold; absent[b]=bool((sight-Lk[c]).abs().sum(-1).min()>.1)
def past():      # a look by lot from its own life
    n,k=random.choice(ARR); return X[n,k%MEM,:D].float().cpu()
for t in range(STEPS):
    look=x[:,:D]; there=x[:,D]>0; sight=x.view(N,T,D+1)[:,:,:D]; alive=(St==1)|(St==2); force=float(Fo[St==2].sum()); stir=(1-math.exp(-(u-lastp)/TAU) if REST else 0.) if FORM=='loop' else (0. if t>2000 else 1.-t/2000); stirsum+=stir
    with torch.no_grad():
        xg=x.to(dev); q=B.now(xg); z=(q*B.w(one(Gv.to(dev)))[:,None]).sum(-1)/8; pr=(z*BETA).softmax(1); s_=strange(xg[:,:D])/ref; out=torch.cat([pr,s_[:,None]],1).cpu()
    pr,odd=out[:,:5],out[:,5]; came=there&((look-prev).abs().sum(1)>.1) if t else there; before=prev if t else look; prev=look.clone()
    if FORM=='loop':
        dist=torch.cdist(look,Lk,compute_mode='donot_use_mm_for_euclid_dist'); dist[:,St==0]=99; near,who=dist.min(1); known=near<.1
        for b in came.nonzero()[:,0].tolist():
            if known[b]:
                i=int(who[b]); Ev[i]=(Ev[i]+[(b,t)])[-16:]; continue
            if odd[b]>.5 and int((St==1).sum())<32:
                i=free()
                if i<0 or (St>0).any() and float((Lk[St>0]-look[b]).abs().sum(1).min())<.1: continue
                Lk[i]=look[b]; j=torch.cdist(before[b:b+1],Lk)[0]; j[St==0]=99; j[i]=99; j=int(j.argmin()) if float(j.min())<.1 else -1; Pa[i]=j if j>=0 else (base[b] if t-bt[b]<=2*BEY and base[b]>=0 and St[base[b]]>0 else -1); KID[i]=u; St[i]=1 if TEST else 2; Fo[i]=1.; Bo[i]=u; Hit[i]=0; Ev[i]=[(b,t)]; Gr[i]=int(P.gr[b,P.p[b]]); cnt['born']+=1
    if FORM!='loop':
        for b in came.nonzero()[:,0].tolist(): ARR.append((b,t))
        if len(ARR)>N*64: ARR=ARR[-N*48:]
    got=(mode==1)&there&((look-Gv).abs().sum(1)<.1)
    for b in range(N):
        left[b]-=1
        if FORM=='dice': break
        if FORM=='lot':
            if bey[b]>0:
                bey[b]-=1
                if mode[b]==1 and (got[b] or left[b]<=0): mode[b]=0
                if mode[b]==0 and random.random()<.1 and ARR: Gv[b]=past(); mode[b]=1; left[b]=10
            elif got[b]: cnt['served']+=1; bey[b]=BEY; mode[b]=0
            elif left[b]<=0 and ARR and t>64: cnt['failed']+=mode[b].item(); Gv[b]=past(); mode[b]=1; left[b]=HOLD
            continue
        if bey[b]>0:      # gone on from what it reached
            bey[b]-=1
            if mode[b]==1 and (got[b] or left[b]<=0): mode[b]=0
            if mode[b]==0 and random.random()<.1:
                c=(St>=2).nonzero()[:,0]
                if len(c): aim(b,int(c[random.randrange(len(c))]),10,sight[b])
            if bey[b]==0: want[b]=-1; mode[b]=0
            continue
        w,c=want[b],cur[b]
        if w>=0 and got[b]:
            base[b]=c; bt[b]=t; tell(b,1)
            if c==w:
                cnt['served']+=1; bey[b]=BEY; mode[b]=0
                if St[w]==1 and absent[b]:
                    Hit[w]+=1
                    if Hit[w]>=TEST:
                        St[w]=2; Fo[w]=1.; cnt['proved']+=1; p=Pa[w]; lastp=u; KID[w]=u
                        if p>=0: KID[p]=u
                        rows.append((t,Gr[w],Gr[p] if p>=0 else -1))
                elif St[w]==2: Fo[w]*=WEAR
            else: aim(b,after(w,c),HOLD,sight[b])
            continue
        if w>=0 and left[b]<=0:
            tell(b,0); fails[b]+=1
            if fails[b]<4: aim(b,begin(b,w,sight[b]),HOLD,sight[b]); continue
            cnt['failed']+=1; want[b]=-1; mode[b]=0
            if St[w]==2: Fo[w]*=WEAR
        if want[b]<0 and random.random()<stir*ROAM: bey[b]=BEY; mode[b]=0; continue
        if want[b]<0:
            c=alive.nonzero()[:,0]; c=c[(St[c]==1)|(St[c]==2)]
            if len(c): c=sorted(c.tolist(),key=lambda i:-Bo[i]); c=c[:max(4,len(c)//8)] if random.random()<YOUNG else c; w=random.choice(c); want[b]=w; fails[b]=0; aim(b,begin(b,w,sight[b]),HOLD,sight[b])
    if FORM=='loop' and t%16==0:
        for i in (St==1).nonzero()[:,0].tolist():
            if u-Bo[i]>AGE: die(i); cnt['stillborn']+=1
        c=(St==2).nonzero()[:,0]
        for i in c[Fo[c]<.1].tolist(): die(i); cnt['worn']+=1
        c=(St==2).nonzero()[:,0]
        if len(c)>CAP:
            for i in sorted(c.tolist(),key=lambda i:KID[i])[:len(c)-CAP]: die(i); cnt['worn']+=1
        bury()
    a=torch.multinomial(pr,1,generator=gen)[:,0]; r=torch.randint(5,(N,),generator=gen); a=torch.where((mode==0)|((torch.rand(N,generator=gen)<stir) if FORM!='loop' else False),r,a); m=t%MEM; X[:,m]=xg.half(); A[:,m]=a.to(dev); P.do(a); ok=P.made>=0; made.index_add_(0,P.made[ok],torch.ones(int(ok.sum()))); best+=float(P.best().float().mean()); x=P.see()
    for _k in range(K if t>=256 else 0):
        lo=max(0,t-MEM+2); half=Bn//2; n=torch.randint(N,(half,),generator=gen); k=torch.randint(lo,t,(half,),generator=gen); dn,dk=[],[]; pool=[i for i in ((St==1)|(St==2)).nonzero()[:,0].tolist() if Ev[i]] if FORM=='loop' else ARR
        for _ in range(half):
            if not pool: break
            e_=random.choice(pool); e_=random.choice(Ev[e_]) if FORM=='loop' else e_; k_=e_[1]-1-random.randrange(12); (k_>=lo and k_<t) and (dn.append(e_[0]),dk.append(k_))
        n=torch.cat([n,torch.tensor(dn,dtype=torch.long)]).to(dev); k=torch.cat([k,torch.tensor(dk,dtype=torch.long)]).to(dev); xs,ac,y=X[n,k%MEM].float(),A[n,k%MEM],X[n,(k+1)%MEM].float(); gn,gk=torch.randint(N,(half,),device=dev),torch.randint(lo,t,(half,),device=dev); G=X[gn,gk%MEM,:D+1].float()
        if FORM=='loop' and (St>0).any(): c=(St>0).nonzero()[:,0]; G=torch.cat([G,one(Lk[c[torch.randint(len(c),(half,),generator=gen)]]).to(dev)])
        elif ARR: j=[random.choice(ARR) for _ in range(half)]; G=torch.cat([G,X[torch.tensor([v[0] for v in j],device=dev),torch.tensor([v[1]%MEM for v in j],device=dev),:D+1].float()])
        qs=B.now(xs)[torch.arange(len(xs),device=dev),ac]; g1=y[:,:D+1]
        with torch.no_grad(): V=torch.einsum('iae,je->iaj',O.now(y),O.w(G)).amax(1)/8+O.b
        f=qs@B.w(G).T/8+B.b; f1=(qs*B.w(g1)).sum(1)/8+B.b; L=(1-GAM)*F.softplus(-f1).mean()+(F.softplus(f)+GAM*V.clamp(max=6).exp()*F.softplus(-f)).mean(); lg=G[G[:,D]>0][:,:D]; er=strange(lg).mean(); opt.zero_grad(); (L+er).backward(); nn.utils.clip_grad_norm_(B.parameters(),1.); opt.step(); u+=1
        with torch.no_grad(): [p.lerp_(z_,SLOW) for p,z_ in zip(O.parameters(),B.parameters())]
        if t%16==0:
            with torch.no_grad(): mx=lg+lg[torch.randperm(len(lg),device=dev)]; mx=mx/mx.norm(dim=1,keepdim=True).clamp(min=1e-6)*D**.5; ref=.98*ref+.02*float(strange(mx).mean())
    if t%SEE==SEE-1:
        c=(St==2).nonzero()[:,0].tolist(); g=sorted(Gr[i] for i in c); hi=int((made>=5).nonzero().max()) if (made>=5).any() else 0; r=dict(t=t+1,hours=(t+1)/5/3600,doings=(t+1)*N,hand=best/SEE,front=hi,highest=int(made.nonzero().max()) if made.any() else 0,alive=len(c),newborn=int((St==1).sum()),road=int((St==3).sum()),force=force,stir=stirsum/SEE,grades=g,**cnt); LOG.append(r)
        print(f"{t+1:6d} {time.time()-t0:5.0f}s {r['hours']:.1f} h a body | at hand {r['hand']:.2f} | made 5 times lately: grade {hi}, highest {r['highest']} | wishes alive {len(c)} (grades {g[0] if g else '-'} to {g[-1] if g else '-'}), newborn {r['newborn']}, on the road {r['road']} | born {cnt['born']} proved {cnt['proved']} stillborn {cnt['stillborn']} worn out {cnt['worn']} | served {cnt['served']} in vain {cnt['failed']} | stirring {r['stir']:.2f} | odd {float(er) if t>=256 else 0:.3f} of {ref:.3f}",flush=True); print('        rung reached when aimed at (what it is made of in sight / not): '+' | '.join(f"{g}: "+' / '.join(f'{rung[(g,z)][0]/rung[(g,z)][1]:.2f} of {rung[(g,z)][1]}' if (g,z) in rung else '-' for z in (True,False)) for g in sorted(set(k[0] for k in rung))[-9:]),flush=True) if FORM=='loop' else None; rung.clear(); made.zero_(); best=0.; stirsum=0.; cnt=dict.fromkeys(cnt,0)
json.dump(dict(log=LOG,proved=rows),open(f'loop_{NAME}.json','w')); torch.save(dict(brain=B.state_dict(),old=O.state_dict(),X=X,A=A,t=STEPS,wishes=(Lk,Pa,St,Fo,Bo,Hit,Gr),place={k:v for k,v in P.state().items()},argv=sys.argv),f'loop_{NAME}.pt'); print('proved, by time and grade:',rows[-20:],'END',flush=True)
