"""python live.py NAME BIRTH HOURS [FROM]      the new child lives: 64 lives side by side, each in order; the only teacher is what comes next.
Settings by word: LIVES T PAIRS LR.  Writes out/NAME.pt (brain, mood, how far) every ten minutes and out/NAME.log.
Read every so often on days nobody lived: how much of what changes was foreseen, beside the strongest mindless answers (the world stays and only the eye has moved; the usual loudness)."""
import os, sys, time, queue, threading, torch, torch.nn.functional as F
from brain import *; from lives import Apart, HZ; from torch.utils.checkpoint import checkpoint
R='D:/ATANOR-experiments/newborn/'; dev='cuda'; E=lambda k,d: type(d)(os.environ.get(k,d))
class World:
    """streams -> what the senses hand over"""
    def __init__(s,n,T,seed,held=False,K=4): s.L=Apart(n,T,seed,held,K); s.v=View(n,dev); s.ear=Ear(dev); s.n,s.T=n,T; s.q=queue.Queue(2); threading.Thread(target=lambda:[s.q.put(s.make()) for _ in iter(int,1)],daemon=True).start()
    def next(s): return s.q.get()
    @torch.no_grad()
    def make(s):
        e,a,c=[x.to(dev,non_blocking=True) for x in s.L.next()]; o=[s.v.look(View.colour(e[:,t])) for t in range(s.T)]
        return torch.stack([Brain.cut_eye(x[0]) for x in o],1),Brain.cut_ear(s.ear(a).flatten(0,1)).view(s.n,s.T,8,160),torch.stack([x[1] for x in o],1),c
class Scale:
    """how much each sense changes by itself: the measure a foresight is held against"""
    def __init__(s): s.e=torch.zeros(5,len(AHEAD),device=dev); s.a=torch.ones(2,device=dev); s.m=torch.zeros(8,160,device=dev); s.w=0
    @torch.no_grad()
    def add(s,j,x0,x1,a1,ok):
        w=ok.float()[:,None,None]; n=(w.sum()+1e-6); d=((x1[...,:48]-x0[...,:48])*2)**2*w; d=d.view(len(d),5,16,48).sum((0,2,3))/(n*16*48); r=.02 if s.w>200 else .2; s.e[:,j]=torch.where(s.e[:,j]==0,d,s.e[:,j]*(1-r)+r*d); s.m=s.m*(1-r)+r*(a1*w).sum(0)/n; v=((a1-s.m)**2*w).view(len(d) if False else len(a1),2,4*160).sum((0,2))/(n*4*160); s.a=s.a*(1-r)+r*v; s.w+=1
def errs(p,q,x1,a1,see,ok):
    w=ok.float()[:,None]*(1 if see is None else (~see).float()); w=w.expand(len(ok),NS) if see is None else w; de=((p-(x1[...,:48]*2-1))**2).mean(2)*w[:,:NE]; da=((q.float()-a1)**2).mean(2)*w[:,NE:]
    return de.view(-1,5,16).sum((0,2))/(w[:,:NE].reshape(-1,5,16).sum((0,2))+1e-6),da.view(-1,2,4).sum((0,2))/(w[:,NE:].reshape(-1,2,4).sum((0,2))+1e-6)
def run(m,mood,W,x,a,g,c,shut=None,deaf=None):
    N,T=x.shape[:2]; z=m.sense(x.flatten(0,1),a.flatten(0,1),g.flatten(0,1),*(None,None) if shut is None else (shut[:,None].expand(N,T).flatten(),deaf[:,None].expand(N,T).flatten())).view(N,T,-1,D); M=[]
    for t in range(T): mood=checkpoint(m.live,z[:,t],mood,use_reentrant=False) if m.training else m.live(z[:,t],mood); M.append(mood)
    return torch.stack(M,1),z
def ok_(c,t,k): return ~c[:,t+1:t+k+1].any(1)
@torch.no_grad()
def held(m,W,rounds=12,wipe=False):
    """on days nobody lived: share of the change foreseen, no hints"""
    m.eval(); mood=m.fresh(W.n,dev); num=torch.zeros(7,len(AHEAD),device=dev); den=num.clone(); den[:]=1e-9
    for r in range(rounds+4):
        x,a,g,c=W.next()
        with torch.autocast('cuda',torch.bfloat16):
            M,_=run(m,mood,W,x,a,g,c); mood=M[:,-1].float()
            if r<4: continue
            for j,k in enumerate(AHEAD):
                t=W.T-1-k; mt=M[:,t]
                if wipe: mt=m.live(m.sense(x[:,t],a[:,t],g[:,t]),m.fresh(W.n,dev))
                p,q,_,_=m.foresee(mt,g[:,t],g[:,t+k],j,x[:,t]); w=ok_(c,t,k); e,b=errs(p,q,x[:,t+k],a[:,t+k],None,w); n=w.float().sum(); num[:5,j]+=e*n; num[5:,j]+=b*n
                d=(((x[:,t+k,:,:48]-restage(x[:,t,:,:48],g[:,t],g[:,t+k]))*2)**2).mean(2)*w[:,None]; den[:5,j]+=d.view(-1,5,16).sum((0,2))/16; u=((a[:,t+k]-S.m)**2).mean(2)*w[:,None]; den[5:,j]+=u.view(-1,2,4).sum((0,2))/4
    m.train(); return 1-num/den
def show(h): return ' | '.join('+'+format(k/HZ,'.1f')+'s middle %.2f rings %.2f %.2f %.2f %.2f sound %.2f %.2f'%tuple(h[:,j].tolist()) for j,k in enumerate(AHEAD))
def main():
    global S
    NAME,BIRTH,HOURS=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); FROM=sys.argv[4] if len(sys.argv)>4 else None; N,T,P,LR=E('LIVES',64),E('T',15),E('PAIRS',6),E('LR',3e-4)
    log=open(f'{R}out/{NAME}.log','a',encoding='utf-8'); say=lambda *x:[print(time.strftime('%m-%d %H:%M:%S'),*x,flush=True,file=f) for f in (sys.stdout,log)]
    torch.manual_seed(BIRTH); torch.backends.cuda.matmul.allow_tf32=True; m=Brain().to(dev); S=Scale(); mood=m.fresh(N,dev); u=0; age=0.
    opt=torch.optim.AdamW([{'params':[p for p in m.parameters() if p.ndim>1],'weight_decay':.02},{'params':[p for p in m.parameters() if p.ndim<2],'weight_decay':0}],lr=LR,betas=(.9,.98),fused=True)
    if FROM:
        o=torch.load(f'{R}out/{FROM}.pt',weights_only=True,map_location=dev); m.load_state_dict(o['m']); opt.load_state_dict(o['opt']); S.e,S.a,S.m,S.w=o['S']; u,age=o['u'],o['age']
        if o['mood'].shape==mood.shape: mood=o['mood']
    W=World(N,T,BIRTH+u); H=World(24,T,7,True,1); say('BORN' if not FROM else 'GOES ON',sys.argv,f'{sum(p.numel() for p in m.parameters())/1e6:.1f}M links,',f'{N} lives, stretches of {T} looks; lived so far {age/3600:.1f} h of life'); t0=time.time(); A=[]; saved=t0; looked=0; warm=1000
    while time.time()-t0<HOURS*3600:
        lr=LR*min(1,(u+1)/warm); [x.update(lr=lr) for x in opt.param_groups]; x,a,g,c=W.next(); r=torch.rand(N,device=dev); shut,deaf=r<.05,(r>=.05)&(r<.15); l=0.; rec=[]
        with torch.autocast('cuda',torch.bfloat16):
            M,z=run(m,mood,W,x,a,g,c,shut,deaf)
            for i in range(P):
                j=int(torch.randint(len(AHEAD),(1,))); k=AHEAD[j]; t=int(torch.randint(0,T-k,(1,))); w=ok_(c,t,k); hint=0 if i%2==0 else int(torch.randint(2,13,(1,))); p,q,f,see=m.foresee(M[:,t],g[:,t],g[:,t+k],j,x[:,t],x[:,t+k],a[:,t+k],hint)
                S.add(j,restage(x[:,t,:,:48],g[:,t],g[:,t+k]),x[:,t+k],a[:,t+k],w); e,b=errs(p,q,x[:,t+k],a[:,t+k],see,w); se,sa=e/(S.e[:,j]+1e-4),b/(S.a+1e-3); own=F.mse_loss(F.layer_norm(m.own(f.detach()).float(),(D,)),F.layer_norm(z[:,t+k,:NS].detach().float(),(D,)),reduction='none').mean((1,2)); l=l+(se.mean()+sa.mean()+(own*w).sum()/(w.sum()+1e-6))/P
                if not hint: rec.append(torch.stack([se.mean().detach(),sa.mean().detach(),own.mean().detach()]))
        opt.zero_grad(set_to_none=True); l.backward(); n=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        if torch.isfinite(n): opt.step(); mood=M[:,-1].detach().float()
        else: say('a broken push thrown away'); mood=m.fresh(N,dev)
        u+=1; age+=N*T/HZ; A.append(torch.cat([torch.stack(rec).mean(0),n[None],mood.abs().mean()[None]]))
        if u%200==0 or u in(10,50): y=torch.stack(A).mean(0).tolist(); A=[]; v=(time.time()-t0); say(f'{u} | {age/3600:.0f} h lived, {N*T/HZ*(u if not FROM else 1)/v if not FROM else 0:.0f} times real time | left unforeseen: sight {y[0]:.3f} sound {y[1]:.3f} own terms {y[2]:.3f} | push {y[3]:.2f} mood {y[4]:.2f} | GB {torch.cuda.max_memory_allocated()/1e9:.1f}')
        if u%2000==0 or u==200: say('   DAYS NOBODY LIVED, share of the change foreseen:',show(held(m,H))); say('   the same with the mood wiped before each look  :',show(held(m,H,wipe=True)))
        if time.time()-saved>600: saved=time.time(); torch.save(dict(m=m.state_dict(),opt=opt.state_dict(),mood=mood,S=(S.e,S.a,S.m,S.w),u=u,age=age),f'{R}out/{NAME}.part'); os.replace(f'{R}out/{NAME}.part',f'{R}out/{NAME}.pt')
    torch.save(dict(m=m.state_dict(),opt=opt.state_dict(),mood=mood,S=(S.e,S.a,S.m,S.w),u=u,age=age),f'{R}out/{NAME}.pt'); say('END',u,f'{age/3600:.0f} h lived'); os._exit(0)
if __name__=='__main__': main()
