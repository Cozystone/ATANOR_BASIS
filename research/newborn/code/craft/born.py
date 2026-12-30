"""NOBODY SAYS "LIVE".  Every body is born with likings drawn by lot ; death only takes bodies away ; a newborn copies the likings of one of the living, a little changed.  In life one brain learns how to bring about what the body it is in likes.
FOUNDER 12-31: living things have no wish to live built in ; those that lived are simply those that are left.
LIKING    a direction z over 21 coarse impressions of the eye: in each of its five rings how much red, green, blue and how much contrast there is, and how much the picture changed.  z is a unit arrow, its first draw is by lot, both signs.  Nobody writes which is good.
LIFE      PPO (Schulman 2017) on z . impression: the body's own liking is the only thing learnt from.  A death teaches NOTHING: no penalty, the trace is cut there and the last doing is left out.
DEATH     the body's likings go with it.  The newborn in its place copies one of the living drawn EVENLY (never the oldest), turned by a small random step (MUT).
KIN       Ackley & Littman 1991 (inborn valuing chosen by death, doing learnt in life) ; Singh, Lewis & Barto 2009.  The thought is not new.
GIVEN     by us: the eye, the 43 doings, how the body feels (world.py), the 21 impressions, one brain for all bodies, MUT, how far she looks ahead (GAM), looseness of the hand.
CUTS      FORM lot: the same deaths, but which arrow is lost and which is copied is by lot, in a bank apart from the bodies (na 04:18 a, 04:43).  World FREE=drink or food: that liking must not spread there.  Transplant: likings of born and lot put into the same still brain (transplant.py).
python born.py NAME FORM SEED DOINGS(millions)      env PORT GAM MUT LOOSE LIVE"""
import sys,os,time,json,math,torch,numpy as np,torch.nn as nn,torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE+'/..',HERE]; from door import *; from child import canvas,eyeof
D=21; RING=['눈 한가운데','가운데 둘레','조금 넓게','넓게','눈앞 전체']; NAMES=[f'{r} {c}' for c in('빨강','초록','파랑') for r in RING]
NAMES=[f'{r}의 {c}' for r in RING for c in('붉은빛','초록빛','푸른빛')]+[f'{r}의 또렷함' for r in RING]+['눈앞이 바뀜']
def impression(e,old):      # 21 coarse impressions ; old: the widest ring a moment ago
    l=e[:,:15].view(len(e),5,3,16,16); g=l.mean(2); c=l.mean((3,4)).flatten(1); s=g.flatten(2).std(2); w=g[:,4]; ch=(w-old).abs().mean((1,2)) if old is not None else torch.zeros(len(e),device=e.device); return torch.cat([c,s,ch[:,None]],1),w
unit=lambda z: z/z.norm(dim=1,keepdim=True)
class Brain(nn.Module):
    def __init__(s,H=512,A=43):
        super().__init__(); s.H=H; s.a=nn.Embedding(A+1,64); s.c1,s.c2=nn.Conv2d(27,64,3,2,1),nn.Conv2d(64,64,3,2,1); s.z=nn.Linear(1024,H); s.g=nn.Sequential(nn.Linear(18+64,128),nn.SiLU(),nn.Linear(128,2*H)); s.n1=nn.LayerNorm(H); s.m=nn.GRUCell(H,H); s.n2=nn.LayerNorm(H); s.l=nn.Sequential(nn.Linear(D,128),nn.SiLU(),nn.Linear(128,2*H)); s.f=nn.Linear(H,H); s.pi,s.v=nn.Linear(H,A),nn.Linear(H,1); s.register_buffer('fr',2.**torch.arange(4)*math.pi); s.register_buffer('mu',torch.zeros(D)); s.register_buffer('sd',torch.ones(D))
        with torch.no_grad(): s.pi.weight.mul_(.01); s.pi.bias.zero_(); s.v.weight.mul_(.1); s.v.bias.zero_(); s.g[2].weight.mul_(.1)
        p=s.m.weight_hh; [nn.init.orthogonal_(p[i*H:(i+1)*H]) for i in range(3)]
    def see(s,e,at,a):
        z=F.silu(s.c2(F.silu(s.c1(e)))).flatten(1); w=(at[:,:,None]*s.fr).flatten(1); k,b=s.g(torch.cat([at*2-1,w.sin(),w.cos(),s.a(a)],1)).chunk(2,1); return s.n1(F.silu(s.z(z))*(1+k)+b)
    def step(s,x,h,like): h=s.m(x,h); k,b=s.l(like*4.6).chunk(2,-1); y=s.n2(h)*(1+k)+b; y=y+F.silu(s.f(y)); return s.pi(y),s.v(y)[...,0],h
def say(z): z=z.tolist(); o=sorted(range(D),key=lambda i:-abs(z[i]))[:3]; return ', '.join(NAMES[i]+(' 좋아함' if z[i]>0 else ' 싫어함') for i in o)
class Window:      # one body for the window, on the processor ; it carries the likings of one of the living
    def __init__(s,f):
        d=torch.load(f,map_location='cpu',weights_only=False); s.b=Brain(d['H']); s.b.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in d['brain'].items()}); s.Z=d['Z'].float(); s.v=eyeof(1,'cpu',int(time.time())%9999); s.reborn()
    def reborn(s): s.h=torch.zeros(1,s.b.H); s.a=torch.tensor([43]); s.v.eye.reset(torch.tensor([0])); s.v.old=None; s.like=s.Z[np.random.randint(len(s.Z))][None]; s.wish=say(s.like[0])
    @torch.no_grad()
    def act(s,p): e,at=s.v.look(canvas(p,'cpu')); l,_,s.h=s.b.step(s.b.see(e,at,s.a),s.h,s.like); s.a=torch.multinomial(l.softmax(1),1)[:,0]; return int(s.a)
if __name__=='__main__':
    E=lambda k,d: type(d)(os.environ.get(k,d)); NAME,FORM,SEED,MIL=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); dev='cuda'; torch.manual_seed(SEED); rng=np.random.default_rng(SEED); GAM,LAM,LOOSE,LR,T,LIVE,MUT,NEW=E('GAM',.98),E('LAM',.95),E('LOOSE',.01),E('LR',3e-4),E('T',64),E('LIVE',0),E('MUT',.02),E('NEW',.02)
    d=Door(E('PORT',8812)); N=d.N; pic,_,our=d.now; B=Brain().to(dev); opt=torch.optim.Adam(B.parameters(),lr=LR,eps=1e-5); V=eyeof(N,dev,SEED); h=torch.zeros(N,B.H,device=dev); a=torch.full((N,),43,device=dev); fresh=torch.ones(N,device=dev); t0=time.time(); n=0; LOG=[]; size=1.; said=0
    lot=torch.Generator(device=dev).manual_seed(SEED+77); draw=lambda k: unit(torch.randn(k,D,device=dev,generator=lot)); Z=draw(N); Bank=Z.clone(); line=np.arange(N); deep=np.zeros(N,int); new=N
    fresh_note=lambda: dict(dead=0,n=0,deeds=[],age=[],acts=np.zeros(43),zs=[],joy=[]); W=fresh_note()
    print('BORN',sys.argv,f'{sum(p.numel() for p in B.parameters())/1e6:.2f} M links, {N} bodies, looks ahead {GAM}, a newborn turns its likings by {MUT}, {NEW} of the newborns are drawn anew',flush=True)
    ev=torch.zeros(T,N,27,16,16,device=dev,dtype=torch.half); ats=torch.zeros(T,N,2,device=dev); pa=torch.zeros(T,N,dtype=torch.long,device=dev); ac=pa.clone(); zs=torch.zeros(T,N,D,device=dev); lp,vs,rw,dn,fr=[torch.zeros(T,N,device=dev) for _ in range(5)]
    e,at=V.look(canvas(pic,dev)); im,wide=impression(e,None); I=[]
    for t in range(150):      # what is usual: taken once from the first moments of dice, then never touched, so that a liking means the same for ever
        pic,x,our=d.do(rng.integers(43,size=N)); e,at=V.look(canvas(pic,dev)); im,wide=impression(e,wide); I.append(im)
        if x.any(): V.eye.reset(torch.from_numpy(np.flatnonzero(x)).to(dev))
    I=torch.cat(I); B.mu.copy_(I.mean(0)); B.sd.copy_(I.std(0).clamp(min=1e-3)); del I
    while n<MIL*1e6:
        h0=h.clone()
        for t in range(T):
            with torch.no_grad(), torch.autocast(dev,dtype=torch.bfloat16): l,v,h=B.step(B.see(e,at,a),h,Z)
            l,v,h=l.float(),v.float(),h.float(); ev[t]=e; ats[t]=at; pa[t]=a; fr[t]=fresh; zs[t]=Z; q=l.log_softmax(1); a=torch.multinomial(q.exp(),1)[:,0]; ac[t]=a; lp[t]=q.gather(1,a[:,None])[:,0]; vs[t]=v; act=a.cpu().numpy(); pic,x,our=d.do(act); e,at=V.look(canvas(pic,dev)); im,wide=impression(e,wide); gone=x>0; dn[t]=torch.from_numpy(gone.astype(np.float32)).to(dev); rw[t]=(((im-B.mu)/B.sd).clamp(-4,4)*Z).sum(1)*(1-GAM); n+=N; W['n']+=N; k=int((x==1).sum()); W['dead']+=k; W['acts']+=np.bincount(act,minlength=43)
            fresh=torch.from_numpy((~gone).astype(np.float32)).to(dev)
            if gone.any():
                w=np.flatnonzero(gone); W['deeds']+=[our[i,19:]>0 for i in w]; W['age']+=our[w,7].tolist(); W['zs']+=[Z[w].cpu()]; i=torch.from_numpy(w).to(dev); h=h.clone(); h[i]=0; a=a.clone(); a[i]=43; V.eye.reset(i)
                pool=np.flatnonzero(~gone) if FORM=='born' else np.arange(N); src=rng.choice(pool,len(w)); to=w if FORM=='born' else rng.choice(N,len(w),replace=False); from_=Z if FORM=='born' else Bank; zn=unit(from_[torch.from_numpy(src).to(dev)]+MUT*torch.randn(len(w),D,device=dev,generator=lot)); an=rng.random(len(w))<NEW; ln,dp=line[src].copy(),deep[src]+1
                if an.any(): j=torch.from_numpy(np.flatnonzero(an)).to(dev); zn[j]=draw(len(j)); ln[an]=np.arange(new,new+an.sum()); new+=int(an.sum()); dp[an]=0
                Z=Z.clone(); Z[i]=zn; line[to]=ln; deep[to]=dp
                if FORM=='lot': Bank[torch.from_numpy(to).to(dev)]=zn      # the neutral twin's arrows live in a bank apart from the bodies: as many lost and copied, by lot ; nobody's liking changes while it lives (na 04:43)
        with torch.no_grad(), torch.autocast(dev,dtype=torch.bfloat16): nv=B.step(B.see(e,at,a),h,Z)[1].float()
        W['joy'].append(float(rw.mean()/(1-GAM))); adv=torch.zeros_like(vs); g=0
        for t in reversed(range(T)): y=nv if t==T-1 else vs[t+1]; go=1-dn[t]; de=(rw[t]+GAM*y-vs[t])*go; g=de+GAM*LAM*go*g; adv[t]=g      # a death teaches nothing
        ret=adv+vs; size=max(.02,(.97*size**2+.03*float(adv.pow(2).mean()))**.5) if n>N*T else float(adv.pow(2).mean()**.5); Kl=[]
        for ep in range(3):
            for m in torch.randperm(N,device=dev).chunk(4):
                with torch.autocast(dev,dtype=torch.bfloat16):
                    xs=B.see(ev[:,m].flatten(0,1).float(),ats[:,m].flatten(0,1),pa[:,m].flatten()).view(T,len(m),-1); hh=h0[m]; P,Q=[],[]
                    for t in range(T):
                        if t: hh=hh*fr[t,m][:,None]
                        l,v,hh=B.step(xs[t],hh,zs[t,m]); P.append(l); Q.append(v)
                q=torch.stack(P).float().log_softmax(-1); v=torch.stack(Q).float(); nl=q.gather(2,ac[:,m][...,None])[...,0]; r=(nl-lp[:,m]).exp(); A=adv[:,m]/size; ok=1-dn[:,m]; L=-(torch.min(r*A,r.clamp(.8,1.2)*A)*ok).mean()+(F.smooth_l1_loss(v/size,ret[:,m]/size,reduction='none')*ok).mean()*.5+LOOSE*(q.exp()*q).sum(-1).mean(); opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(B.parameters(),.5); opt.step(); Kl.append(float((lp[:,m]-nl).mean().detach()))
        if n-said>=E('SAY',500000):
            said=n; life=W['n']/max(1,W['dead']); De=np.mean(W['deeds'],0) if W['deeds'] else np.zeros(67); top=np.argsort(-W['acts'])[:6]; mz=(Z if FORM=='born' else Bank).mean(0); one=float(mz.norm()); ls,ct=np.unique(line,return_counts=True); LOG.append([n,life,float(De.sum()),one,len(ls),float(deep.mean())]+De[:22].round(3).tolist()+mz.tolist())
            print(f"{n/1e6:6.1f} M {time.time()-t0:6.0f}s | a life lasts {life:5.0f} (longest {np.max(W['age'] or [0]):.0f}) | drank {De[4]:.2f} ate {De[2]:.2f} woke {De[15]:.2f} wood {De[0]:.2f} table {De[1]:.2f} pick {De[5]:.2f} sword {De[6]:.2f} stone {De[9]:.2f} zombie {De[8]:.2f} plant {De[7]:.2f} all {De.sum():.2f} | lines alive {len(ls)}, largest {ct.max()/N:.2f}, {deep.mean():.0f} births deep, alike {one:.2f} | gets what it likes {np.mean(W['joy']):+.2f} | "+' '.join(f"{DOINGS[i]}:{W['acts'][i]/W['n']:.2f}" for i in top)+f" | moved {np.mean(Kl):.3f}\n        likes: "+' ; '.join(f"{NAMES[i]} {mz[i]:+.2f}" for i in sorted(range(D),key=lambda i:-abs(float(mz[i])))[:6]),flush=True); json.dump(LOG,open(f'{HERE}/born_{NAME}.json','w')); W=fresh_note()
            if LIVE:
                z=dict(kind='born',brain={k:v.half().cpu() if v.is_floating_point() else v.cpu() for k,v in B.state_dict().items()},H=B.H,n=n,Z=Z.half().cpu()); torch.save(z,HERE+'/child_now.tmp'); os.replace(HERE+'/child_now.tmp',HERE+'/child_now.pt'); json.dump(dict(lives=[[r[0],r[1]] for r in LOG],dice=E('DICE',264.),say=f'가로: 모든 몸이 한 동작을 합친 수 (지금 {n/1e4:.0f}만). 세로: 한 몸이 평균 몇 동작이나 사는가.'),open(HERE+'/growth.json','w',encoding='utf-8'),ensure_ascii=False)
    torch.save(dict(brain=B.state_dict(),H=B.H,n=n,Z=Z,line=line,deep=deep,log=LOG,argv=sys.argv),f'{HERE}/born_{NAME}.pt'); print('END',flush=True)
