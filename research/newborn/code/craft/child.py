"""One brain, many bodies, one law: what a dying body did fades, what a living body did stays.
IN     only the picture of the land through the founder's newborn eye (27 maps of 16 by 16, its jumps its own reflex), where the eye points, and the doing just done.  No hunger number, no points, no list of deeds.
LAW    the only thing that ever counts is that a body ends.  She guesses from each moment how near the end is (V) ; when it went better than guessed, what was just done grows likelier, when worse, less.  On paper that is reinforcement learning with a single penalty, at death (PPO, Schulman 2017 ; GAE).  It IS a reward, the only one, and given by us.  Known tools, nothing new in them.
GIVEN  by us: the eye, the 43 doings, how the body feels, how far ahead the end counts (GAM), how loose the hand stays (LOOSE).
CUT    the need itself: a world where food never falls, one where drink never falls (world.py FREE) ; eating must be missing in the first, drinking in the second.  FORM lot: same world, same brain, but the deaths are told to the wrong bodies (as many, drawn by lot).  FORM dice: no learning.
python child.py NAME FORM SEED DOINGS(millions)      env PORT GAM LOOSE LIVE=1 (the window follows this one)"""
import sys,os,time,json,math,torch,numpy as np,torch.nn as nn,torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE+'/..',HERE]; from door import *
def canvas(p,dev): x=torch.zeros(len(p),128,128,3,device=dev); x[:,19:109,9:119]=torch.from_numpy(p.copy()).to(dev).float(); return x
class Brain(nn.Module):
    def __init__(s,H=512,A=43):
        super().__init__(); s.H=H; s.a=nn.Embedding(A+1,64); s.c1,s.c2=nn.Conv2d(27,64,3,2,1),nn.Conv2d(64,64,3,2,1); s.z=nn.Linear(1024,H); s.g=nn.Sequential(nn.Linear(18+64,128),nn.SiLU(),nn.Linear(128,2*H)); s.n1=nn.LayerNorm(H); s.m=nn.GRUCell(H,H); s.n2=nn.LayerNorm(H); s.f=nn.Linear(H,H); s.pi,s.v=nn.Linear(H,A),nn.Linear(H,1); s.register_buffer('fr',2.**torch.arange(4)*math.pi)
        with torch.no_grad(): s.pi.weight.mul_(.01); s.pi.bias.zero_(); s.v.weight.mul_(.1); s.v.bias.zero_(); s.g[2].weight.mul_(.1)
        for p in(s.m.weight_hh,): nn.init.orthogonal_(p[:H]); nn.init.orthogonal_(p[H:2*H]); nn.init.orthogonal_(p[2*H:])
    def see(s,e,at,a):
        z=F.silu(s.c2(F.silu(s.c1(e)))).flatten(1); w=(at[:,:,None]*s.fr).flatten(1); k,b=s.g(torch.cat([at*2-1,w.sin(),w.cos(),s.a(a)],1)).chunk(2,1); return s.n1(F.silu(s.z(z))*(1+k)+b)
    def step(s,x,h): h=s.m(x,h); y=s.n2(h); y=y+F.silu(s.f(y)); return s.pi(y),s.v(y)[:,0],h
def eyeof(N,dev,seed=0):
    from brain import View; return View(N,dev,H=128,seed=seed)
class Window:      # one body for the window, on the processor
    def __init__(s,f):
        d=torch.load(f,map_location='cpu',weights_only=False); s.b=Brain(d['H']); s.b.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in d['brain'].items()}); s.v=eyeof(1,'cpu',int(time.time())%9999); s.reborn()
    def reborn(s): s.h=torch.zeros(1,s.b.H); s.a=torch.tensor([43]); s.v.eye.reset(torch.tensor([0])); s.v.old=None
    @torch.no_grad()
    def act(s,p): e,at=s.v.look(canvas(p,'cpu')); l,_,s.h=s.b.step(s.b.see(e,at,s.a),s.h); s.a=torch.multinomial(l.softmax(1),1)[:,0]; return int(s.a)
if __name__=='__main__':
    E=lambda k,d: type(d)(os.environ.get(k,d)); NAME,FORM,SEED,MIL=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); dev='cuda'; torch.manual_seed(SEED); rng=np.random.default_rng(SEED); GAM,LAM,LOOSE,LR,T,LIVE=E('GAM',.997),E('LAM',.95),E('LOOSE',.01),E('LR',3e-4),E('T',64),E('LIVE',0); torch.backends.cudnn.benchmark=True
    d=Door(E('PORT',8801)); N=d.N; pic,_,our=d.now; pic=pic.copy(); B=Brain().to(dev); opt=torch.optim.Adam(B.parameters(),lr=LR,eps=1e-5); V=eyeof(N,dev,SEED); h=torch.zeros(N,B.H,device=dev); a=torch.full((N,),43,device=dev); fresh=torch.ones(N,device=dev); t0=time.time(); n=0; LOG=[]; W=dict(dead=0,n=0,deeds=[],age=[],acts=np.zeros(43)); said=0; size=.05
    print('CHILD',sys.argv,f'{sum(p.numel() for p in B.parameters())/1e6:.2f} M links, {N} bodies, how far the end counts {GAM}, looseness {LOOSE}',flush=True)
    ev=torch.zeros(T,N,27,16,16,device=dev,dtype=torch.half); ats=torch.zeros(T,N,2,device=dev); pa=torch.zeros(T,N,dtype=torch.long,device=dev); ac=pa.clone(); lp,vs,rw,dn,fr=[torch.zeros(T,N,device=dev) for _ in range(5)]
    def look():
        e,at=V.look(canvas(pic,dev)); return e,at
    e,at=look()
    while n<MIL*1e6:
        h0=h.clone()
        for t in range(T):
            with torch.no_grad(), torch.autocast(dev,dtype=torch.bfloat16):
                l,v,h=B.step(B.see(e,at,a),h)
            l,v,h=l.float(),v.float(),h.float(); ev[t]=e; ats[t]=at; pa[t]=a; fr[t]=fresh; q=l.log_softmax(1); a=torch.multinomial(q.exp(),1)[:,0] if FORM!='dice' else torch.randint(43,(N,),device=dev); ac[t]=a; lp[t]=q.gather(1,a[:,None])[:,0]; vs[t]=v; act=a.cpu().numpy(); pic,x,our=d.do(act); dead=x==1; k=int(dead.sum()); told=dead if FORM!='lot' else np.isin(np.arange(N),rng.permutation(N)[:k]); rw[t]=-torch.from_numpy(told.astype(np.float32)).to(dev); dn[t]=torch.from_numpy((told|(x==2)).astype(np.float32)).to(dev); n+=N; W['n']+=N; W['dead']+=k; W['acts']+=np.bincount(act,minlength=43)
            if x.any(): w=np.flatnonzero(x); W['deeds']+=[our[i,19:]>0 for i in w]; W['age']+=our[w,7].tolist(); i=torch.from_numpy(w).to(dev); h=h.clone(); h[i]=0; a=a.clone(); a[i]=43; V.eye.reset(i)
            fresh=torch.from_numpy((x==0).astype(np.float32)).to(dev); e,at=look()
        if FORM!='dice':
            with torch.no_grad(), torch.autocast(dev,dtype=torch.bfloat16): nv=B.step(B.see(e,at,a),h)[1].float()
            adv=torch.zeros_like(vs); g=0
            for t in reversed(range(T)): y=nv if t==T-1 else vs[t+1]; go=1-dn[t]; de=rw[t]+GAM*y*go-vs[t]; g=de+GAM*LAM*go*g; adv[t]=g
            ret=adv+vs; Kl=[]; size=max(.02,(.97*size**2+.03*float(adv.pow(2).mean()))**.5)      # one slow measure of how large a surprise usually is ; never made anew in each handful (na 04:10)
            for ep in range(3):
                for m in torch.randperm(N,device=dev).chunk(4):
                    with torch.autocast(dev,dtype=torch.bfloat16):
                        xs=B.see(ev[:,m].flatten(0,1).float(),ats[:,m].flatten(0,1),pa[:,m].flatten()).view(T,len(m),-1); hh=h0[m]; P,Q=[],[]
                        for t in range(T):
                            if t: hh=hh*fr[t,m][:,None]
                            l,v,hh=B.step(xs[t],hh); P.append(l); Q.append(v)
                    q=torch.stack(P).float().log_softmax(-1); v=torch.stack(Q).float(); nl=q.gather(2,ac[:,m][...,None])[...,0]; r=(nl-lp[:,m]).exp(); A=adv[:,m]/size; L=-torch.min(r*A,r.clamp(.8,1.2)*A).mean()+.5*F.smooth_l1_loss(v,ret[:,m],beta=.1)*4+LOOSE*(q.exp()*q).sum(-1).mean(); opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(B.parameters(),.5); opt.step(); Kl.append(float((lp[:,m]-nl).mean().detach()))
        if n-said>=E('SAY',500000):
            said=n; life=W['n']/max(1,W['dead']); D=np.mean(W['deeds'],0) if W['deeds'] else np.zeros(67); s=D.sum(); LOG.append([n,life,float(s)]+D[:22].round(3).tolist()); top=np.argsort(-W['acts'])[:6]
            print(f"{n/1e6:6.1f} M doings {time.time()-t0:6.0f}s | a life lasts {life:6.0f} (of the dead {np.mean(W['age'] or [0]):.0f}, longest {np.max(W['age'] or [0]):.0f}) | deeds a life {s:.2f}: drank {D[4]:.2f} ate {D[2]:.2f} woke {D[15]:.2f} wood {D[0]:.2f} table {D[1]:.2f} pickaxe {D[5]:.2f} sword {D[6]:.2f} stone {D[9]:.2f} zombie {D[8]:.2f} | does "+' '.join(f"{DOINGS[i]}:{W['acts'][i]/W['n']:.2f}" for i in top)+(f" | sure {vs.mean():.2f} moved {np.mean(Kl):.3f} size {size:.3f}" if FORM!='dice' else ''),flush=True); W=dict(dead=0,n=0,deeds=[],age=[],acts=np.zeros(43)); json.dump(LOG,open(f'{HERE}/child_{NAME}.json','w'))
            if LIVE:
                z=dict(brain={k:v.half().cpu() if v.is_floating_point() else v.cpu() for k,v in B.state_dict().items()},H=B.H,n=n); torch.save(z,HERE+'/child_now.tmp'); os.replace(HERE+'/child_now.tmp',HERE+'/child_now.pt'); json.dump(dict(lives=[[r[0],r[1]] for r in LOG],dice=E('DICE',264.),say=f'가로: 모든 몸이 한 동작을 합친 수 (지금 {n/1e4:.0f}만). 세로: 한 몸이 평균 몇 동작이나 사는가.'),open(HERE+'/growth.json','w',encoding='utf-8'),ensure_ascii=False)
    torch.save(dict(brain=B.state_dict(),H=B.H,n=n,log=LOG,argv=sys.argv),f'{HERE}/child_{NAME}.pt'); print('END',flush=True)
