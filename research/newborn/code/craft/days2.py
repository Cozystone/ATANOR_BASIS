"""SECOND FORM of days.py, 12-31 07:20, after y1b missed both bars (water 7.6 of 100, cow 5.2) and na's reading of 07:14.  What is otherwise:
             gone over 120 times a day of living, not 12 (y1b had 720 mends in all, the bench hand 14,540) ; question 1 is asked of the moment ALONE, without the doing (the parent strikes only at water, so "strike" betrayed where she stood) ; some first days are never gone over and question 2 is read on them ;
             the hand is equally open everywhere (as if 4 doings were left), nothing is chosen on practice days ; the ruler: a third wish for the right looks, a third for the looks of the OTHER need, a third for looks by lot, 32 looks each ; at the end the wished ones once more with a stranger's eyes ; twin "other": a day of the same kind, only doing and odds are another's.
           THIS IS THE LAST EXCUSE FOR THIS LAW ON THESE DAYS, said beforehand.
FIRST DAYS, THEN HER OWN LIFE (founder 12-31: "give the early experiences on purpose, each once, leave them in it like an afterimage, and let it live its real life" ; lead 07:05, after the first form missed).
WHY ANEW   firstdays.py missed for three measured reasons: the wish was a straight line over 21 mean colours and meant "less blue" (water is blue) ; her sums went on with her own best guess, which led days never contradict ; and there was no life of her own after the first days.
LAW        the one that climbed on the bench: which later look OF MY DAY belongs to this moment and this doing.  Two questions, one net, no points, nobody's opinion of what is good:
             1 of the later looks of this day, which one came after THIS moment and doing (held against the other looks of the same day)
             2 of the 43 doings, which one was it that this later look came after, with the known odds of that doing (whoever chose it) taken out ; so what the parent USED to do teaches nothing, only what followed on it
           "Later" is as life went, not as she guesses it would go.
WISH       a look she could have: 32 real looks, the middle of the picture only (what is round her body).  A doing is drawn by lot, as much likelier as it makes one of those looks likelier (always so sharp that 4 doings stay open).
FIRST DAYS .5 M looks.  led: the parent leads 5 to 25 doings, then lets go for 3 to 15 (doings by lot), and so on ; in the led ones 3 in 10 are her own wriggling.  (Were she led all the time, every doing would end well, and what a doing brings could not be seen.)   dice: all by lot.   other: led, but each day is kept with another body's doings.
OWN LIFE   1 M looks, nobody leads, one doing in ten by lot.  She wishes for looks out of her own past days, drawn by lot, a new one every 20 doings.  Learning goes on ; half of what she goes over again is first days (the afterimage), half lately lived.
TEST       the maker's fixed days: alone, new lands, dry or hungry at daybreak, nothing learnt meanwhile, 3 days of each.  The looks to wish for (right after drinking or eating, when the lack was gone) are taken from led days nobody is taught: A RULER for asking, the same for every arm.
BAR        written 07:20, before the first look.  At the last point, WATER: the right wish over the best habit with eyes shut (47.7 of 100) by more than 2 errors, AND at least 2 times the other need's wish and the wish by lot, each by more than 2 errors, AND with a stranger's eyes under half of its own.  COW the same against 7.9.  Both: it holds.  One: said as one.  None: this law falls, for these days.
GIVEN      by us: the first days and their order, the lack set at daybreak, a parent who knows the land, the known odds of a doing, the middle of the picture as what is wished, days of 100 doings.
KIN        contrastive reinforcement learning (Eysenbach 2022), C-learning (2020), hindsight and goal imitation (Andrychowicz 2017, Ghosh 2019).  Not new.
python days2.py NAME ARM SEED [LOOKS M]      env PORT GAM LR FIRST"""
import sys,os,time,json,math,torch,numpy as np,torch.nn as nn,torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE+'/..',HERE]; from door import DOINGS; from child import canvas,eyeof; from door_fast import Wide; from eye_fast import Look
E=lambda k,d: type(d)(os.environ.get(k,d)); NAME,ARM,SEED=sys.argv[1],sys.argv[2],int(sys.argv[3]); MIL=float(sys.argv[4]) if len(sys.argv)>4 else 1.5; assert ARM in('led','dice','other'); dev='cuda'; torch.manual_seed(SEED); rng=np.random.default_rng(SEED)
GAM,LR,FIRST,MIX,DAY,A,H,M,C,S,DAYS,U=E('GAM',.9),E('LR',3e-4),E('FIRST',.5),.3,100,43,512,64,24,E('KEEP',1536),E('DAYS',3),E('U',120); d=Wide(E('PORT',8871)); N=d.N; assert d.k==89 and N%4==0; t0=time.time(); i_=torch.arange(N,device=dev)
class Net(nn.Module):
    def __init__(s,X=64):
        super().__init__(); s.a=nn.Embedding(A+1,64); s.c1,s.c2=nn.Conv2d(27,64,3,2,1),nn.Conv2d(64,64,3,2,1); s.z=nn.Linear(1024,H); s.g=nn.Sequential(nn.Linear(18+64,128),nn.SiLU(),nn.Linear(128,2*H)); s.n1=nn.LayerNorm(H); s.m=nn.GRU(H,H); s.n2=nn.LayerNorm(H); s.f=nn.Linear(H,H); s.o=nn.Linear(H,(A+1)*X); s.X=X; s.k=nn.Parameter(torch.zeros(())); s.register_buffer('fr',2.**torch.arange(4)*math.pi)
        s.w1,s.w2=nn.Conv2d(7,64,3,2,1),nn.Conv2d(64,64,3,2,1); s.w3=nn.Sequential(nn.Linear(1024,H),nn.SiLU(),nn.LayerNorm(H),nn.Linear(H,X))
        with torch.no_grad(): s.g[2].weight.mul_(.1); [nn.init.orthogonal_(s.m.weight_hh_l0[i*H:(i+1)*H]) for i in range(3)]
    def see(s,e,at,a): z=F.silu(s.c2(F.silu(s.c1(e)))).flatten(1); w=(at[:,:,None]*s.fr).flatten(1); k,b=s.g(torch.cat([at*2-1,w.sin(),w.cos(),s.a(a)],1)).chunk(2,1); return s.n1(F.silu(s.z(z))*(1+k)+b)
    def mind(s,h,base=False): y=s.n2(h); y=y+F.silu(s.f(y)); o=s.o(y).unflatten(-1,(A+1,s.X)); q=o[...,:A,:]; q=o[...,A:,:]+q-q.mean(-2,keepdim=True); return (q,o[...,A,:]) if base else q      # ..., doings, X
    def look(s,g,mid): m=torch.zeros_like(g[:,:1]); m[:,:,5:11,5:11]=1; m=torch.where(mid[:,None,None,None],m,torch.ones_like(m)); return s.w3(F.silu(s.w2(F.silu(s.w1(torch.cat([g*m,m],1))))).flatten(1))
B=Net().to(dev); opt=torch.optim.AdamW(B.parameters(),LR,weight_decay=1e-4,fused=True); V=eyeof(N,dev,SEED); eye=Look(V); e=at=None; h=torch.zeros(1,N,H,device=dev); a=torch.full((N,),A,device=dev); WHOLE=[9,10,11,21,22,23]; amp=lambda: torch.autocast(dev,dtype=torch.bfloat16)
def store(): z=lambda *q,t: torch.zeros(S,DAY,*q,dtype=t,device=dev); return dict(e=z(27,16,16,t=torch.uint8),at=z(2,t=torch.float),pa=z(t=torch.uint8),ac=z(t=torch.uint8),mu=z(A,t=torch.half),n=torch.zeros(S,dtype=torch.long,device=dev),had=0)
OLD,NEW=store(),store(); OPEN=E('OPEN',4.); D_=dict(e=torch.zeros(N,DAY,27,16,16,dtype=torch.uint8,device=dev),at=torch.zeros(N,DAY,2,device=dev),pa=torch.zeros(N,DAY,dtype=torch.uint8,device=dev),ac=torch.zeros(N,DAY,dtype=torch.uint8,device=dev),mu=torch.zeros(N,DAY,A,dtype=torch.half,device=dev))
def daybreak(code):
    global e,at
    pic,_,our=d.do(np.full(N,code)); V.eye.reset(i_)
    if e is None: e,at=eye.take(torch.from_numpy(np.array(pic)),*V.look(canvas(pic,dev)))
    else: eye.reborn(i_); eye.go(d.pin)
    h.zero_(); a.fill_(A); return our.copy()
def even(f):      # so sharp that exp(entropy) is OPEN, for every body alike
    f=f-f.amax(-1,keepdim=True); lo=torch.full_like(f[:,:1],-6.); hi=-lo+6
    for _ in range(18): m=(lo+hi)/2; q=(f*m.exp()).log_softmax(-1); o=-(q.exp()*q).sum(-1,keepdim=True)>math.log(OPEN); lo,hi=torch.where(o,m,lo),torch.where(o,hi,m)
    return (f*((lo+hi)/2).exp()).softmax(-1)
goal=lambda e8: e8[:,WHOLE].float()/255
@torch.no_grad()
def think(w=None,sharp=1.,e_=None,at_=None):      # w: N, some, X: the looks wished for.  Gives the odds of the 43 doings
    with amp(): x=B.see(e if e_ is None else e_,at if at_ is None else at_,a)
    _,h_=B.m(x.float()[None],h); h.copy_(h_)
    if w is None: return None
    with amp(): p=B.mind(h[0])
    f=-torch.cdist(p.float(),w)*B.k.exp(); f=f.logsumexp(-1)-math.log(w.shape[1]); return even(f)
far=5*(N//10)
def live(how,sharp=1.,code=205,keep=True,watch=None):      # one day.  how: led, dice, own
    our=daybreak(code); lead=np.ones(N,bool); left=rng.integers(5,26,size=N); ln=np.full(N,DAY); W=None; U_=torch.full((N,A),1/A,device=dev); food=[]
    for t in range(DAY-1):
        if keep: D_['e'][:,t]=(e*255).round().byte(); D_['at'][:,t]=at; D_['pa'][:,t]=a.byte()
        if how=='own':
            if t%20==0: W=wishes(N)[:,None]
            P=think(W,sharp)*.9+.1/A; act=torch.multinomial(P,1)[:,0].cpu().numpy(); mu=P
        elif how=='dice': act=rng.integers(A,size=N); mu=U_
        else: act=np.where(lead,99,rng.integers(A,size=N))
        old=our; _,x,our=d.do(act); eye.go(d.pin); our=our.copy(); made,want=our[:,86].astype(int),our[:,87].astype(int)
        if how=='led':
            r=lead&(want>=0); q=np.full((N,A),1/A,np.float32); q[r]=MIX/A; q[np.flatnonzero(r),want[r]]+=1-MIX; mu=torch.from_numpy(q).to(dev); left-=1; s=left<=0; lead=lead^s; left=np.where(s,np.where(lead,rng.integers(5,26,size=N),rng.integers(3,16,size=N)),left)
        go=torch.from_numpy(made).to(dev); a.copy_(go)
        if keep: D_['ac'][:,t]=go.byte(); D_['mu'][:,t]=mu.log().half()
        ln=np.where((x>0)&(ln==DAY),t+1,ln)      # whoever died: the day ends with the last look of its own
        if watch is not None: watch(t,old,our,ln)
    if keep: D_['e'][:,DAY-1]=(e*255).round().byte(); D_['at'][:,DAY-1]=at; D_['pa'][:,DAY-1]=a.byte()
    return torch.from_numpy(ln).to(dev)
def put(Q,ln,roll=0):
    sel=torch.arange(N,device=dev); had=Q['had']; to=(torch.arange(N,device=dev)+had)%S if Q is NEW or had+N<=S else torch.randint(had+N,(N,),device=dev); ok=to<S; to,sel=to[ok],sel[ok]      # the first days: an even sample of all of them ; lately lived: the last ones
    for k in D_: v=D_[k]; Q[k][to]=(torch.roll(v,roll,0) if roll and k in('ac','mu') else v)[sel]
    Q['n'][to]=ln[sel]; Q['had']+=N
have=lambda Q: min(Q['had'],S)
@torch.no_grad()
def wishes(k):      # looks out of her own days, by lot
    out=[]
    for Q,m in(((OLD,k-k//2),(NEW,k//2)) if have(NEW) else ((OLD,k),)): i=torch.randint(have(Q),(m,),device=dev); t=(torch.rand(m,device=dev)*Q['n'][i]).long(); out.append(Q['e'][i,t])
    g=torch.cat(out)[torch.randperm(k,device=dev)]
    with amp(): w=B.look(goal(g),torch.ones(k,dtype=torch.bool,device=dev))
    return w.float()
eyeC=torch.eye(C,dtype=torch.bool,device=dev); tab=torch.arange(C,device=dev).repeat(64); NOTE=[]
def mend(own,held=None):
    M=64
    if held is not None: pass
    elif own: i,j=torch.randint(have(OLD),(M//2,),device=dev),torch.randint(have(NEW),(M//2,),device=dev); G={k:torch.cat([OLD[k][i],NEW[k][j]]) for k in(*D_,'n')}
    else: i=torch.randint(have(OLD),(M,),device=dev); G={k:OLD[k][i] for k in(*D_,'n')}
    if held is not None: G=held
    n=G['n']; M=len(n)
    with amp(): x=B.see(G['e'].flatten(0,1).float()/255,G['at'].flatten(0,1),G['pa'].flatten().long())
    y,_=B.m(x.float().view(M,DAY,H).transpose(0,1)); y=y.transpose(0,1)[:,:DAY-1]
    t=torch.arange(DAY-1,device=dev)[None].expand(M,-1); back=1+torch.empty(M,DAY-1,device=dev).exponential_(-math.log(GAM)).long(); to=t+back; ok=to<n[:,None]; to=to.clamp(max=DAY-1); m_=torch.arange(M,device=dev)[:,None]; ac=G['ac'][:,:DAY-1].long()
    raw=goal(G['e'].flatten(0,1)); mid=(torch.rand(M,device=dev)<.5)
    with amp(): p,p0=B.mind(y,True); g=B.look(raw,mid.repeat_interleave(DAY))
    p,p0,g=p.float(),p0.float(),g.float().view(M,DAY,-1); gt=g[m_,to]; k=B.k.exp()
    f=-(p-gt[:,:,None]).norm(dim=-1)*k; L2=F.cross_entropy((f+G['mu'][:,:DAY-1].float())[ok],ac[ok]); 
    base=-G['mu'][:,:DAY-1].float().gather(2,ac[...,None])[...,0][ok].mean()
    if held is not None: return float(base-L2)
    q=(torch.rand(M,DAY-1,device=dev)+ok).topk(C,1)[1]; o=ok.gather(1,q); f=-torch.cdist(p0[m_,q],gt.gather(1,q[...,None].expand(-1,-1,gt.shape[-1])))*k
    r=raw.view(M,DAY,6,16,16)[m_,to.gather(1,q)]; r=r.flatten(2); w=torch.zeros(16,16,device=dev); w[5:11,5:11]=1; r=torch.where(mid[:,None,None],r*w.flatten().repeat(6),r); alike=(torch.cdist(r,r,p=1)/torch.where(mid,216.,1536.)[:,None,None]<.004)&~eyeC; bad=~o
    f=f.masked_fill(alike,-1e4); f1=f.masked_fill(bad[:,None,:],-1e4); f2=f.transpose(1,2).masked_fill(bad[:,None,:],-1e4); tg=torch.where(o.flatten(),tab,-100); L1=(F.cross_entropy(f1.flatten(0,1),tg)+F.cross_entropy(f2.flatten(0,1),tg))/2
    opt.zero_grad(set_to_none=True); (L1+L2).backward(); nn.utils.clip_grad_norm_(B.parameters(),1.); opt.step(); NOTE.append(torch.stack([L1.detach(),(f1.flatten(0,1)[tg>=0]>-5e3).float().sum(-1).log().mean(),base-L2.detach()]))
# the asking ruler: looks right after a sip (a meal) with which the lack was gone, from three led days that are never taught
ASK=[[],[],[]]
def watch(t,old,our,ln):
    if t<1: return
    for k,c in((0,2),(1,1)): i=np.flatnonzero((our[:,88]==k)&(our[:,c]>old[:,c])&(our[:,c]>=5)&(ln==DAY)); ASK[k]+=[(e[torch.from_numpy(i).to(dev)]*255).round().byte()] if len(i) else []
    if t%9==0: ASK[2].append((e[torch.randperm(N,device=dev)[:24]]*255).round().byte())
for j in range(4): ln_=live('led',keep=j==3,watch=watch if j<3 else None)
HELD={k:D_[k][:64].clone() for k in D_}; HELD['n']=ln_[:64].clone()
ASK=[torch.cat(q) for q in ASK]; part=np.arange(N)%3; print('DAYS',sys.argv,f'{sum(p.numel() for p in B.parameters())/1e6:.2f} M links, {N} bodies ; looks to ask with: after drinking {len(ASK[0])}, after eating {len(ASK[1])}, by lot {len(ASK[2])}',flush=True)
@torch.no_grad()
def ask(kind,code,strange=False):      # thirds: the right wish, the other need's, by lot ; strange: she sees what another body of the same third sees
    c=2-kind; Q=lambda g: B.look(goal(g),torch.ones(len(g),dtype=torch.bool,device=dev)).float(); w=torch.stack([Q(ASK[j][torch.randint(len(ASK[j]),(32,),device=dev)]) for j in(kind,1-kind,2)])[torch.from_numpy(part).to(dev)]
    old=None; daybreak(code); got,many,first,acts=np.zeros(N,bool),np.zeros(N),np.full(N,DAY),np.zeros((N,A)); dead=np.zeros(N,bool); to=torch.roll(i_[:N//3*3],3*(N//7)); to=torch.cat([to,i_[N//3*3:]])
    for t in range(DAY-1):
        P=think(w,e_=e[to] if strange else None,at_=at[to] if strange else None); a.copy_(torch.multinomial(P,1)[:,0]); _,x,our=d.do(a.cpu().numpy()); eye.go(d.pin); made=our[:,86].astype(int); acts[np.arange(N),made]+=1; dead|=x>0; up=(our[:,c]>old)&~dead if t else np.zeros(N,bool); old=our[:,c].copy(); first=np.where(up&~got,t,first); got|=up; many+=up
    return got,many,first,acts
def tell(R,g_): got,many,first=[np.concatenate([q[i][g_] for q in R]) for i in range(3)]; p=sum(q[3][g_].sum(0) for q in R); p=p/p.sum(); return dict(n=len(got),share=float(got.mean()),many=float(many.mean()),first=float(np.median(first[got])) if got.any() else -1,open=float(np.exp(-(p*np.log(p+1e-12)).sum())),top=' '.join(f'{DOINGS[i]}:{p[i]:.2f}' for i in np.argsort(-p)[:4]))
LOG=[]; sharp=1.; WHO=('right wish','the other need','by lot')
def say(n,last=False):
    G=[held() for _ in range(4)]; out=[]
    for k in(0,1):
        R=[ask(k,1000+10*j+k) for j in range(DAYS)]; out.append([tell(R,part==j) for j in range(3)])
        if last: R=[ask(k,1000+10*j+k,True) for j in range(DAYS)]; out[-1].append(tell(R,part==0))
    LOG.append((n,out)); json.dump(LOG,open(f'{HERE}/days2_{NAME}.json','w')); q=torch.stack(NOTE).mean(0).tolist() if NOTE else [0,0,0]; NOTE.clear()
    print(f"{n/1e6:5.2f} M {time.time()-t0:4.0f}s | which later look {q[0]:.2f} (blind {q[1]:.2f}), which doing: {q[2]:.4f} nats over its odds, on days never gone over {np.mean(G):.4f}"+''.join(f" | {nm} "+', '.join(f"{w} {100*v['share']:.1f}" for w,v in zip((*WHO,"stranger's eyes"),o))+f" of 100 ({o[0]['n']} days ; {o[0]['many']:.2f} a day, first at {o[0]['first']:.0f} ; {o[0]['top']})" for nm,o in zip(('WATER','COW'),out)),flush=True)
@torch.no_grad()
def held(): return mend(False,HELD)
n=0; say(0); marks=[q for q in E('MARKS','.5,1,1.5,2,3,4,6').split(',') if float(q)<=MIL]; marks=[float(q) for q in marks]; k=0
while marks:
    first=n<FIRST*1e6; ln=live(('dice' if ARM=='dice' else 'led') if first else 'own',sharp); put(OLD if first else NEW,ln,far if first and ARM=='other' else 0); n+=N*(DAY-1); k+=1
    if first or have(NEW)>0: [mend(not first) for _ in range(U)]
    if n>=marks[0]*1e6: marks.pop(0); say(n,not marks); torch.save(dict(net=B.state_dict(),n=n,log=LOG,argv=sys.argv,ASK=[q[:64].cpu() for q in ASK]),f'{HERE}/days2_{NAME}.pt')
RIV=json.load(open(f'{HERE}/firstdays_rivals.json')); out=[]
for i,nm in enumerate(('WATER','COW')):
    w,o,l,x=LOG[-1][1][i]; b=max((v[i] for q,v in RIV.items() if q.startswith('habit')),key=lambda z:z['share']); er=lambda u,v: 2*(u['share']*(1-u['share'])/u['n']+v['share']*(1-v['share'])/v['n'])**.5; T_=dict(habit=w['share']>b['share']+er(w,b),other=w['share']>=2*o['share'] and w['share']>o['share']+er(w,o),lot=w['share']>=2*l['share'] and w['share']>l['share']+er(w,l),eyes=x['share']<w['share']/2); out.append(all(T_.values()))
    print(f"BAR {nm}: right wish {100*w['share']:.1f} | eyes shut {100*b['share']:.1f} | other need {100*o['share']:.1f} | by lot {100*l['share']:.1f} | stranger's eyes {100*x['share']:.1f} | "+' '.join(f"{k} {'holds' if v else 'MISSED'}" for k,v in T_.items()),flush=True)
print('END',flush=True); sys.exit(0 if all(out) else 6 if any(out) else 7)
