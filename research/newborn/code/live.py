"""python live.py NAME BIRTH HOURS [FROM]      the new child lives: 64 lives side by side, each in order; the only teacher is what comes next.
Settings by word: LIVES T PAIRS LR OWN (1: foresight in its own terms teaches the brain too; 0: only the drawing does).  Writes out/NAME.pt every ten minutes and out/NAME.log.
Every so often it is asked about a day nobody lived: how much was foreseen of what the strongest mindless answer leaves open.  That answer: the world stays and only the eye moves, faded toward the usual picture as much as fits best; the last sound goes on, faded the same way."""
import os, sys, time, copy, queue, threading, torch, torch.nn.functional as F
from brain import *; from lives import Apart, HZ; from rival import Rival; from torch.utils.checkpoint import checkpoint
R='D:/ATANOR-experiments/newborn/'; dev='cuda'; E=lambda k,d: type(d)(os.environ.get(k,d)); K=len(AHEAD)
class World:
    """streams -> what the senses hand over, and the round pictures themselves (for asking 'if I look there')"""
    def __init__(s,n,T,seed,held=False,K=4): s.L=Apart(n,T,seed,held,K); s.v=View(n,dev); s.ear=Ear(dev); s.n,s.T=n,T; s.q=queue.Queue(2); threading.Thread(target=lambda:[s.q.put(s.make()) for _ in iter(int,1)],daemon=True).start()
    def next(s): return s.q.get()
    @torch.no_grad()
    def make(s):
        e,a,c=[x.to(dev,non_blocking=True) for x in s.L.next()]; o=[]; W=[]
        for t in range(s.T): o.append(s.v.look(View.colour(e[:,t]))); W.append(s.v.now.to(torch.uint8))
        return torch.stack([Brain.cut_eye(x[0]) for x in o],1),Brain.cut_ear(s.ear(a).flatten(0,1)).view(s.n,s.T,8,160),torch.stack([x[1] for x in o],1),c,torch.stack(W,1)
def there(g):      # a place to ask about, fixed without knowing what comes: here, a jump of the usual size, or anywhere in the view
    j=(g+torch.randn_like(g)*.15).clamp(.05,.95); r=torch.rand(len(g),1,device=g.device); return torch.where(r<.34,g,torch.where(r<.67,j,torch.rand_like(g)*.9+.05))
def full(x): return torch.cat([x,torch.zeros_like(x)],-1)      # a peeked look has colours only
class Scale:
    """the strongest mindless answer, fitted to what was lived, and what it leaves open"""
    def __init__(s): s.me=torch.full((80,48),.3,device=dev); s.ma=torch.zeros(8,160,device=dev); s.v=torch.zeros(3,7,K,device=dev); s.w=0
    def parts(s,b,y,ba,ya,ok):      # sums a ring / a band: b.y, b.b, y.y
        w=ok.float(); n=w.sum()+1e-6; b,y=(b-s.me)*2,(y-s.me)*2; ba,ya=ba-s.ma,ya-s.ma; f=lambda q:(q.view(len(q),5,-1).mean(2)*w[:,None]).sum(0)/n; h=lambda q:(q.view(len(q),2,-1).mean(2)*w[:,None]).sum(0)/n
        return torch.stack([torch.cat([f(b*y),h(ba*ya)]),torch.cat([f(b*b),h(ba*ba)]),torch.cat([f(y*y),h(ya*ya)])])
    @torch.no_grad()
    def add(s,j,b,y,ba,ya,ok):
        r=.01 if s.w>300 else .1; w=ok.float()[:,None,None]; n=w.sum()+1e-6; s.me+=r*((y*w).sum(0)/n-s.me); s.ma+=r*((ya*w).sum(0)/n-s.ma); p=s.parts(b,y,ba,ya,ok); s.v[:,:,j]=torch.where(s.v[:,:,j]==0,p,s.v[:,:,j]*(1-r)+r*p); s.w+=1
    def fade(s): return s.v[0]/(s.v[1]+1e-9)
    def left(s): return (s.v[2]-s.v[0]**2/(s.v[1]+1e-9)).clamp(min=1e-5)
    def state(s): return (s.me,s.ma,s.v,s.w)
    def load(s,o): s.me,s.ma,s.v,s.w=o
def ln(z): return F.layer_norm(z.float(),(D,))
class Terms:
    """the mindless answers in its own terms: the usual answer of each place; and the look it has now, read again at the asked place, faded to the usual as fits best.  Only a ruler: nothing here teaches"""
    def __init__(s): s.me=torch.zeros(NS,D,device=dev); s.v=torch.zeros(3,2,K,device=dev); s.w=0
    @staticmethod
    def now(slow,x,a,g,q): return ln(slow.sense(full(restage(x[...,:48],g,q)),a,q)[:,:NS])
    def parts(s,b,y,w): b,y=b-s.me,y-s.me; h=lambda q:torch.stack([(q[:,:NE].mean((1,2))*w).sum(),(q[:,NE:].mean((1,2))*w).sum()]); return torch.stack([h(b*y),h(b*b),h(y*y)])
    @torch.no_grad()
    def add(s,j,b,y,ok):
        w=ok.float(); r=.02 if s.w>50 else .2; s.me+=(1. if s.w==0 else r)*((y*w[:,None,None]).sum(0)/(w.sum()+1e-6)-s.me); s.w+=1
        for k in j.unique().tolist():
            i=j==k; p=s.parts(b[i],y[i],w[i])/(w[i].sum()+1e-6); s.v[:,:,k]=torch.where(s.v[2,:,k]==0,p,s.v[:,:,k]*(1-r)+r*p)
    def fade(s): return s.v[0]/(s.v[1]+1e-9)
    def left(s): return (s.v[2]-s.v[0]**2/(s.v[1]+1e-9)).mean().item(),s.v[2].mean().item()      # the present look faded, the usual
def errs(p,q,y,ya,see,ok):
    w=ok.float()[:,None].expand(len(ok),NS)*(1. if see is None else (~see).float()); de=((p.float()-(y*2-1))**2).mean(2)*w[:,:NE]; da=((q.float()-ya)**2).mean(2)*w[:,NE:]
    return torch.cat([de.view(-1,5,16).sum((0,2))/(w[:,:NE].reshape(-1,5,16).sum((0,2))+1e-6),da.view(-1,2,4).sum((0,2))/(w[:,NE:].reshape(-1,2,4).sum((0,2))+1e-6)])
def run(m,mood,x,a,g,shut=None,deaf=None):
    N,T=x.shape[:2]; z=m.sense(x.flatten(0,1),a.flatten(0,1),g.flatten(0,1),*(None,None) if shut is None else (shut[:,None].expand(N,T).flatten(),deaf[:,None].expand(N,T).flatten())).view(N,T,-1,D); M=[]
    for t in range(T): mood=checkpoint(m.live,z[:,t],mood,use_reentrant=False) if m.training else m.live(z[:,t],mood); M.append(mood)
    return torch.stack(M,1),z
def ok_(c,t,k): return ~c[:,t+1:t+k+1].any(1)
class Asked:
    """a day nobody lived, the same film and the same questions for: its own mood gone on / the mood begun anew this stretch / another life's mood, one look ago"""
    def __init__(s,n=24,T=15): s.W=World(n,T,7,True,1); s.keep=None
    @torch.no_grad()
    def __call__(s,m,S,slow,Tm,Rv=None,rounds=16):
        m.eval(); W=s.W; mood=m.fresh(W.n,dev); num=torch.zeros(3,7,K,device=dev); den=torch.full((7,K),1e-9,device=dev); al=S.fade(); s.own=torch.zeros(3,2,K,device=dev); on=torch.zeros(K,device=dev)+1e-9; af=Tm.fade(); s.nl=torch.zeros(4,2,K,W.n,device=dev); s.rv=torch.zeros(5,K,device=dev); lx=None; s.dl=torch.zeros(2,K,W.n,device=dev); torch.manual_seed(5)
        if s.keep is None: s.keep=[W.next() for _ in range(rounds+4)]; s.keep=[[y.cpu() for y in o] for o in s.keep]      # always the same film
        for r,o in enumerate(s.keep):
            x,a,g,c,P=[y.to(dev) for y in o]
            with torch.autocast('cuda',torch.bfloat16):
                M,z=run(m,mood,x,a,g); last=mood; mood=M[:,-1].float()
                was,lx=lx,(x[:,-1,:,:48],g[:,-1])
                if r<4: continue
                M2,_=run(m,m.fresh(W.n,dev),x,a,g)
                for j,k in enumerate(AHEAD):
                    t=W.T-1-k if k<14 else 0; q=there(g[:,t]); w=ok_(c,t,k); y=W.v.peek(P[:,t+k],q); tw_=Rival.two(x,g,c,was,t,q); b=tw_[0]; n=w.float().sum(); other=m.live(z[:,t],(M[:,t-1] if t else last).roll(1,0))
                    for i,mt in enumerate((M[:,t],M2[:,t],other)): 
                        p,h,f,_=m.foresee(mt,g[:,t],q,j,x[:,t],a[:,t],was=tw_[1]); num[i,:,j]+=errs(p,h,y,a[:,t+k],None,w)*n; s.nl[i,:,j]+=torch.stack([((p.float()-(y*2-1))**2).mean((1,2)),((h.float()-a[:,t+k])**2).mean((1,2))])*w
                        if i==0: tz=ln(slow.sense(full(y),a[:,t+k],q)[:,:NS]); v=w.float(); on[j]+=n; s.own[0,:,j]+=Tm.parts(ln(m.own(f))-tz+Tm.me,tz,v)[1]; u=Tm.parts(Tm.now(slow,x[:,t],a[:,t],g[:,t],q),tz,v); s.own[1,:,j]+=u[2]; s.own[2,:,j]+=u[2]-2*af[:,j]*u[0]+af[:,j]**2*u[1]
                    if Rv is not None: e_=((Rv.says(*tw_,j)-y)**2).mean(2)*4*w[:,None]; s.nl[3,0,j]+=e_.mean(1); s.rv[:,j]+=e_.view(-1,5,16).mean(2).sum(0)
                    u=S.parts(b,y,goes(a[:,t]),a[:,t+k],w); den[:,j]+=(u[2]-2*al[:,j]*u[0]+al[:,j]**2*u[1])*n; fe=S.me*2-1+(b-S.me)*2*al[:5,j].repeat_interleave(16)[None,:,None]; fh=S.ma+(goes(a[:,t])-S.ma)*al[5:,j].repeat_interleave(4)[None,:,None]; s.dl[:,j]+=torch.stack([((fe-(y*2-1))**2).mean((1,2)),((fh-a[:,t+k])**2).mean((1,2))])*w
        s.own/=on; s.rv=1-s.rv/den[:5]; m.train(); torch.seed(); return 1-num/den
def show(h): return ' | '.join('+'+format(k/HZ,'.1f')+'s middle %.2f rings %.2f %.2f %.2f %.2f sound %.2f %.2f'%tuple(h[:,j].tolist()) for j,k in enumerate(AHEAD))
def sure(H):      # sight and sound over all whiles, with the doubt that comes from which 24 lives were asked (each left out once)
    N,D_=H.nl,H.dl; L=D_.shape[-1]; f=lambda n,d:1-(n.sum(-1)/(d.sum(-1)+1e-9)).mean(-1); o=[]
    for n,g in (('beyond the mindless answer',lambda n,d:f(n[0],d)),('living on against anew',lambda n,d:f(n[0],d)-f(n[1],d)),("own mood against another's",lambda n,d:f(n[0],d)-f(n[2],d)),('AGAINST THE SMALL RIVAL of the same hours',lambda n,d:f(n[0],d)-f(n[3],d))):
        a=g(N,D_); J=torch.stack([g(torch.cat([N[...,:i],N[...,i+1:]],-1),torch.cat([D_[...,:i],D_[...,i+1:]],-1)) for i in range(L)]); e=((J-J.mean(0))**2).sum(0).mul((L-1)/L).sqrt(); o.append(f'{n}: sight {a[0]:+.3f} (doubt {e[0]:.3f})'+('' if 'RIVAL' in n else f' sound {a[1]:+.3f} ({e[1]:.3f})'))
    return ' | '.join(o)
def tell(o): return ' | '.join('+'+format(k/HZ,'.1f')+'s sight %.2f (usual %.2f, now faded %.2f) sound %.2f (%.2f, %.2f)'%tuple(o[:,:,j].t().flatten().tolist()) for j,k in enumerate(AHEAD))
def main():
    NAME,BIRTH,HOURS=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); FROM=sys.argv[4] if len(sys.argv)>4 else None; N,T,P,LR,OWN=E('LIVES',64),E('T',15),E('PAIRS',24),E('LR',3e-4),E('OWN',1)
    log=open(f'{R}out/{NAME}.log','a',encoding='utf-8'); say=lambda *x:[print(time.strftime('%m-%d %H:%M:%S'),*x,flush=True,file=f) for f in (sys.stdout,log)]
    torch.manual_seed(BIRTH); torch.backends.cuda.matmul.allow_tf32=True; m=Brain().to(dev); S=Scale(); Tm=Terms(); Rv=Rival(dev); lx=None; mood=m.fresh(N,dev); u=0; age=0.; slow=copy.deepcopy(m).requires_grad_(False)
    quick={'stay','usual','hum'}; draws=('blank','when','fore','fn','kn','stay','usual','hum','see','hear','own'); hand=lambda n:n.split('.')[0] in draws
    mk=lambda P:torch.optim.AdamW([{'params':[p for n,p in P if p.ndim>1 and n not in quick],'weight_decay':.02},{'params':[p for n,p in P if p.ndim<2 and n not in quick],'weight_decay':0},{'params':[p for n,p in P if n in quick],'weight_decay':0,'quick':1}],lr=LR,betas=(.9,.98),fused=True)
    PD=[(n,p) for n,p in m.named_parameters() if hand(n)]; PL=[(n,p) for n,p in m.named_parameters() if not hand(n)]; od,opt=mk(PD),mk(PL)      # the drawing part mends itself after every handful of questions, senses and mood once a stretch (maker, 12-30: same film, same card, .063 against .047 on the held day, ONE birth each)      # the plainest habits are learnt first
    if FROM:
        o=torch.load(f'{R}out/{FROM}.pt',weights_only=True,map_location=dev); m.load_state_dict(o['m']); slow.load_state_dict(o['slow']); opt.load_state_dict(o['opt']); od.load_state_dict(o['od']); S.load(o['S']); u,age=o['u'],o['age']
        if 'rival' in o: Rv.load(o['rival'])
        if 'terms' in o: Tm.me,Tm.v,Tm.w=o['terms']
        if o['mood'].shape==mood.shape: mood=o['mood']
    def keep(): torch.save(dict(m=m.state_dict(),slow=slow.state_dict(),opt=opt.state_dict(),od=od.state_dict(),mood=mood,S=S.state(),terms=(Tm.me,Tm.v,Tm.w),rival=Rv.state(),u=u,age=age),f'{R}out/{NAME}.part'); os.replace(f'{R}out/{NAME}.part',f'{R}out/{NAME}.pt')
    W=World(N,T,BIRTH+u); H=Asked(); say('BORN' if not FROM else 'GOES ON',sys.argv,f'own terms teach: {bool(OWN)}; {sum(p.numel() for p in m.parameters())/1e6:.1f}M links, {N} lives, stretches of {T} looks; lived so far {age/3600:.1f} h of life'); t0=time.time(); A=[]; saved=t0; u0=u; wait=0.; fast=[p for n,p in m.named_parameters()]; slo=[p for n,p in slow.named_parameters()]
    while time.time()-t0<HOURS*3600 and age<1000*3600:      # no birth lives more than a thousand hours, every repeat counted
        lr=LR*min(1,(u+1)/30); [x.update(lr=1.5e-3 if x.get('quick') else lr) for o_ in (opt,od) for x in o_.param_groups]; tw=time.time(); x,a,g,c,V=W.next(); wait+=time.time()-tw; r=torch.rand(N,device=dev); shut,deaf=r<.05,(r>=.05)&(r<.15); l=0.; rec=[]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16): M,z=run(m,mood,x,a,g,shut,deaf)
        Md=M.detach().requires_grad_(); C=4      # questions are asked four at a time; what each teaches is gathered at the mood and goes back through the life once
        RQ=[]
        for i in range(P//C):
            hint=0 if i%2==0 else int(torch.randint(2,13,(1,))); Q=[]
            for _ in range(C): j=int(torch.randint(K,(1,))); k=AHEAD[j]; t=int(torch.randint(0,T-k,(1,))); q=there(g[:,t]); w=ok_(c,t,k); y=W.v.peek(V[:,t+k],q); two=Rv.two(x,g,c,lx,t,q); RQ.append((*two,y,torch.full((N,),j,device=dev),w)); S.add(j,two[0],y,goes(a[:,t]),a[:,t+k],w); Q.append((torch.full((N,),j,device=dev),Md[:,t],g[:,t],q,x[:,t],a[:,t],y,a[:,t+k],w,two[1]))
            jj,mt,g1,q,x1,a1,y,ya,w,w0=[torch.cat(o) for o in zip(*Q)]
            with torch.autocast('cuda',torch.bfloat16):
                p,h,f,see=m.foresee(mt,g1,q,jj,x1,a1,full(y),ya,hint,w0); lf=S.left(); v=w.float()/(w.sum()+1e-6); vis=torch.ones(len(w),NS,device=dev) if see is None else (~see).float(); de=((p-(y*2-1))**2).mean(2)*vis[:,:NE]; da=((h-ya)**2).mean(2)*vis[:,NE:]
                es=(de.view(-1,5,16).sum(2)/(vis[:,:NE].reshape(-1,5,16).sum(2)+1e-6)/lf[:5].t()[jj]).mean(1); ea=(da.view(-1,2,4).sum(2)/(vis[:,NE:].reshape(-1,2,4).sum(2)+1e-6)/lf[5:].t()[jj]).mean(1); es,ea=(es*v).sum(),(ea*v).sum(); l=es+ea
                if not hint:
                    with torch.no_grad(): 
                        tz=F.layer_norm(slow.sense(full(y),ya,q)[:,:NS].float(),(D,))
                        if i==0 and u%8==0: Tm.add(jj,Terms.now(slow,x1,a1,g1,q),tz,w)
                    d=((F.layer_norm(m.own(f if OWN else f.detach()).float(),(D,))-tz)**2).mean(2); own=((d[:,:NE].mean(1)+d[:,NE:].mean(1))/2*v).sum(); l=l+2*own; rec.append(torch.stack([es.detach(),ea.detach(),own.detach(),tz.std(0).mean()]))
            (l*C/P).backward(); nd=torch.nn.utils.clip_grad_norm_([p for _,p in PD],1.)
            if torch.isfinite(nd): od.step()
            od.zero_grad(set_to_none=True)
        M.backward(Md.grad); Rv.learn(*[torch.cat(o) for o in zip(*RQ)],S.left()[:5]); lx=(x[:,-1,:,:48],g[:,-1])
        n=torch.nn.utils.clip_grad_norm_([p for _,p in PL],1.)
        if torch.isfinite(n):
            opt.step(); mood=M[:,-1].detach().float()
            with torch.no_grad(): torch._foreach_lerp_(slo,fast,.004)
        else: say('a broken push thrown away'); mood=m.fresh(N,dev)
        u+=1; age+=N*T/HZ; A.append(torch.cat([torch.stack(rec).mean(0),n[None],mood.abs().mean()[None]]))
        if u%200==0 or u-u0 in(10,50): y=torch.stack(A).mean(0).tolist(); A=[]; say(f'{u} | {age/3600:.0f} h lived, {N*T/HZ*(u-u0)/(time.time()-t0):.0f} times real time (waiting for the world {wait/(time.time()-t0):.0%}) | of what the mindless answer leaves open, still open: sight {y[0]:.3f} sound {y[1]:.3f} | own terms {y[2]:.3f} (mindless: usual {Tm.left()[1]:.3f}, now faded {Tm.left()[0]:.3f}) | push {y[4]:.2f} mood {y[5]:.2f} | GB {torch.cuda.max_memory_allocated()/1e9:.1f}')
        if u%1000==0 or u==200:
            h=H(m,S,slow,Tm,Rv); [say(f'   {n}:',show(h[i])) for i,n in enumerate(('A DAY NOBODY LIVED, foreseen beyond the mindless answer','   mood begun anew this stretch  ',"   another life's mood, one look on"))]; say('      own terms, left open that day:',tell(H.own)); say('      the small rival, sight, middle .. widest:',' | '.join(f'+{k/HZ:.1f}s '+' '.join('%.2f'%v for v in H.rv[:,j].tolist()) for j,k in enumerate(AHEAD))); say('      IN ONE LINE,',sure(H))
        if time.time()-saved>600: saved=time.time(); keep()
    keep(); h=H(m,S,slow,Tm,Rv); [say(f'   {n}:',show(h[i])) for i,n in enumerate(('A DAY NOBODY LIVED','anew',"another's"))]; say('      own terms, left open that day:',tell(H.own)); say('      the small rival, sight, middle .. widest:',' | '.join(f'+{k/HZ:.1f}s '+' '.join('%.2f'%v for v in H.rv[:,j].tolist()) for j,k in enumerate(AHEAD))); say('      IN ONE LINE,',sure(H)); say('END',u,f'{age/3600:.0f} h lived'); sys.stdout.flush(); os._exit(0)
if __name__=='__main__': main()
