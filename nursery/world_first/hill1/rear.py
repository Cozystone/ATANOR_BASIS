"""Before birth (blueprint v3): one small net is shaped over very many short lives, each in a body nobody has had before.
It learns one thing, to foresee.  At each look: what it will feel next.  And for stretches of two seconds with its ears stopped: how it must be sounding, from how its body moves (or keeps still) and from what it has lived so far.  For this its links have to hold which movement goes with which sound.
First a womb time: the body moves by itself in bursts, now here, now there, with pauses (the general movements of a child before birth).  What later moves the body learns there to foresee how the body will move next; so its first own movements go on as the body was used to.  Then it moves by itself, and its tremble comes in the same bursts: trembling everywhere at once tells nothing about what hangs where (measured, 12-29).
What shapes its moving is felt with its own foresight and nothing else.  Every two seconds it imagines, from where it stands, how it would sound had it kept still, and how far off it would be even then, because the world does things of itself.  The farther what it really hears is from that stillness, beyond what the world does of itself, the more it is "because of me".  From this is taken how tired it is (the strength that is gone, squared: the wholeness of the first bedrock, 11-21).  Both weigh one; no number between them is chosen.
It knows stillness from living it: now and then its body rests of itself for one whole stretch of two seconds, and the imagined stillness, and how far off that is, are learned from just these.  So keeping still feels like nothing on the average, and so does moving where it changes nothing.  (try3, 12-29: an earlier form learned to fool itself and felt "because of me" also when the bell rang by itself.)
What felt better than expected becomes a little more likely (PPO, Schulman 2017).  The scale that says what was to be expected knows only what the child itself feels and is thrown away at birth.  Nothing is paid for newness, surprise, being right, or trembling.
The truth of the world is printed beside, as our ruler; it never enters the rearing (only with TRUTH=1, which is a ruler for the method and never a child).
python rear.py NAME RULE SEED MINUTES [LIVES]"""
import sys,os,time,math,json,torch,torch.nn as nn,torch.nn.functional as F
from light import *
from net import Brain
V_=lambda k,d: float(os.environ.get(k,d)); GAM=V_('GAM',.99); LAM=.95; T=int(V_('T',64)); EPO=int(V_('EPO',3)); PARTS=int(V_('PARTS',4)); LR=V_('LR',5e-4); KLT=V_('KLT',.02); LW=V_('LW',1e-3); WOMB=V_('WOMB',5); TRUTH=V_('TRUTH',0); K=15; UE=.3; PREST=.15; PDEAF=.35      # K looks: two seconds; UE: the unit in which the ear is foreseen; PREST: how often a stretch is one of rest; PDEAF: how often one is foreseen with ears stopped
class Scale(nn.Module):      # what was to be expected from here on; only for the rearing
    def __init__(s,n): super().__init__(); s.f=nn.Sequential(nn.Linear(n,384),nn.ELU(),nn.Linear(384,256),nn.ELU(),nn.Linear(256,1))
    def forward(s,x): return s.f(x)[...,0]
def logp(a,m,l): return (-.5*((a-m)*torch.exp(-l))**2-l-.9189385).sum(-1)
class Womb:      # movement that comes by itself, before it moves by itself: one burst after the other, each of two to eight neighbouring joints to and fro in one rhythm, for about 1.2 s, with pauses of about half a second.  Later its tremble comes in the same bursts (LOUD makes their mean square one)
    LOUD=3.1
    def __init__(s,B,dev,g): s.B,s.dev,s.g=B,dev,g; z=lambda *k: torch.zeros(B,*k,device=dev); s.on=z()>0; s.m=z(16); s.ph=z(); s.half=z()+4; s.sg=z()+1; s.u=z(16); s.b=z(16)
    def go(s):
        r=lambda *k: torch.rand(*k,device=s.dev,generator=s.g); B=s.B; f=r(B); end=s.on&(f<DT/1.2); new=~s.on&(f<DT/.5); s.on=(s.on&~end)|new; n=2+(r(B)*7).long(); a=(r(B)*(17-n)).long(); j=torch.arange(16,device=s.dev); m=((j>=a[:,None])&(j<(a+n)[:,None])).float()*(r(B,16)*.7+.3)*((r(B,16)<.5)*2.-1); s.m=torch.where(new[:,None],m,s.m); s.half=torch.where(new,3+(r(B)*6).floor(),s.half); s.ph=torch.where(new,0,s.ph+1); fl=s.on&(s.ph>=s.half); s.sg=torch.where(fl,-s.sg,s.sg); s.ph=torch.where(fl,0,s.ph); s.b=s.sg[:,None]*s.m*s.on[:,None]; s.u=torch.where(s.b!=0,s.b,s.u); return s.u
class Felt:
    """because of me: beside the life, an imagined stillness, begun anew every K looks; and which stretches are of rest, and which are practised with ears stopped"""
    def __init__(s,net,B,dev,g): z=lambda *k: torch.zeros(B,*k,device=dev); s.net,s.B,s.dev,s.g=net,B,dev,g; s.seg=torch.randint(0,K,(B,),device=dev,generator=g); s.S0=net.born(B,dev); s.o0=z(NO); s.e0,s.n0=z(NE),z(NE); s.fresh=z()<1; s.rest=z()>0; s.deaf=z()>0
    def begin(s,o):      # a new stretch, for those whose time it is
        s.m0=(s.seg>=K)|s.fresh; s.fresh=torch.zeros_like(s.fresh); s.seg=torch.where(s.m0,0,s.seg); f=torch.rand(s.B,device=s.dev,generator=s.g); s.rest=torch.where(s.m0,f<PREST,s.rest); s.deaf=torch.where(s.m0,f<PREST+PDEAF,s.deaf); h=o.clone(); h[:,NJ:2*NJ]=0; h[:,EAR]=0; h[:,STOP]=1; s.keep=s.o0; s.o0=torch.where(s.m0[:,None],h,s.o0); s.base=o[:,EAR]*s.m0[:,None]
    def practise(s,o): d=o.clone(); d[:,EAR]=0; d[:,STOP]=1; k=(s.seg>0)[:,None]; return torch.where(k&s.rest[:,None],s.o0,torch.where(k&s.deaf[:,None],d,o))      # what is given to it when it practises: ears stopped, and in a stretch of rest the body as it stood at its beginning
    def step(s,o,S):      # one look of the child itself and of its imagined stillness
        x,m,l,X=s.net.step(torch.cat([o,s.keep]),torch.cat([S,s.S0])); B=s.B; x,x0=x.chunk(2); S,S0=X.chunk(2); s.S0=torch.where(s.m0.view(-1,*([1]*(S.dim()-1))),S,S0); x0=torch.where(s.m0[:,None],x,x0); e,n=s.net.both(x0,s.o0[:,-NJ:]); s.e0=(s.base+e[:,EAR]*UE).clamp(-.1,5); s.n0=n*UE; return x,m[:B],l[:B],S
    def heard(s,o): return ((o[:,EAR]-s.e0).abs()-s.n0).sum(1)
    def sees(s): return torch.cat([s.e0,s.n0,s.seg[:,None]/K],1)
def corr(a): n=max(a[0],1); a=[x/n for x in a]; return (a[5]-a[1]*a[2])/math.sqrt(max((a[3]-a[1]**2)*(a[4]-a[2]**2),1e-9))
def main():
    name,rule,seed,mins=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); B=int(sys.argv[5]) if len(sys.argv)>5 else 2048; dev='cuda'; torch.manual_seed(seed); g=torch.Generator(dev).manual_seed(seed+1); kw=json.loads(os.environ.get('NET','{}')); w=Light(B,seed*1000+7); net=Brain(rule,no=NO,feel=FEEL,**kw).to(dev); o=w.start(); S=net.born(B,dev); NZ=NO+net.h+2*NE+1; sc=Scale(NZ).to(dev); opt=torch.optim.Adam([{'params':net.parameters()},{'params':sc.parameters(),'lr':1e-3}],lr=LR,eps=1e-5)
    fs=torch.ones(FEEL,device=dev)*.1; fs[EAR]=UE; init=os.environ.get('FROM')
    if init: z=torch.load(f'out/{init}.pt',weights_only=False); net.load_state_dict(z['net']); fs=z['fs'].to(dev)
    R_=lambda *k: torch.rand(*k,device=dev,generator=g); life=lambda k: torch.randint(20,49,(k,),device=dev,generator=g); wins=(life(B)*R_(B)).long()+1; rs=torch.ones((),device=dev)*3; wo=Womb(B,dev,g); fe=Felt(net,B,dev,g); t0=time.time(); up=0; lr=LR; beta=1.; log=open(f'out/{name}.log','a'); A=torch.zeros(30,device=dev); C=torch.zeros(8,device=dev); body=torch.ones(FEEL,dtype=torch.bool,device=dev); body[EAR]=False; ears=[]; print(name,rule,'links',sum(p.numel() for p in net.parameters()),'lives',B,'womb',WOMB,'RULER: rewarded by the truth' if TRUTH else '',flush=True)
    while time.time()-t0<mins*60:
        womb=time.time()-t0<WOMB*60; feel=not womb or up%10==0; O,Od=torch.empty(T+1,B,NO,device=dev),torch.empty(T,B,NO,device=dev); U=torch.empty(T,B,16,device=dev); Df,Rs=[torch.zeros(T,B,dtype=torch.bool,device=dev) for _ in range(2)]; Sb=S
        if not womb: P,R=[torch.empty(T,B,device=dev) for _ in range(2)]; Z=torch.empty(T+1,B,NZ,device=dev); Mm,Ll=[torch.empty(T,B,16,device=dev) for _ in range(2)]
        with torch.no_grad():
            for t in range(T):
                held=o[:,-NJ:]; fe.begin(o); O[t]=o; Od[t]=fe.practise(o); Df[t]=fe.deaf&(fe.seg>0); Rs[t]=fe.rest
                if feel: x,m,l,S=fe.step(o,S); w.mark(fe.m0)
                else: x,m,l,S=net.step(o,S)
                if womb: a=wo.go()
                else: wo.go(); a=m+torch.exp(l)*(Womb.LOUD*wo.b+.2*torch.randn(B,16,device=dev,generator=g)); P[t]=logp(a,m,l); Mm[t]=m; Ll[t]=l; Z[t]=torch.cat([o,x,fe.sees()],1)
                a=torch.where(fe.rest[:,None],held,a); wo.u=torch.where(fe.rest[:,None],held,wo.u); U[t]=a; u=a.clamp(-1,1)
                o,r,e=w.step(u,turn=t%4==0,ruler=feel)
                if feel:
                    mine=fe.heard(o); tired=(1-w.E)**2; aw=(~fe.rest).float(); ti=(w.typ==1)*aw; se=(w.typ==2)*aw; go=w.go; n=go.mean(1)+1e-4; lim=((go*w.part_).sum(1)/w.part_.sum(1).clamp(min=1)/n).clamp(max=8); ho=((go*w.home).sum(1)/w.home.sum(1).clamp(min=1)/n).clamp(max=8); sec=w.since*DT; k=w.kind; f3=((sec>.6)&(sec<3)).float(); q=lambda c: [lim*c,c]; late=(sec>6).float(); hk=(w.home.sum(1)>0).float(); true=w.mine*aw; mine_=mine*aw
                    if not womb: R[t]=(w.mine if TRUTH else mine)-tired
                    C+=torch.stack([aw,mine_,true,mine_**2,true**2,mine_*true,mine*fe.rest,fe.rest.float()]).sum(1); A+=torch.stack([mine*ti,ti,mine*se,se,true*ti,ti,mine*(w.typ==0)*aw,(w.typ==0)*aw,tired,torch.ones_like(ti),e,torch.ones_like(ti),*q(ti*late),*q(ti*f3*(k==1)*(w.nth>2)),*q(ti*f3*(k==2)),ho*f3*se*hk,f3*se*hk,ho*(k==3)*ti*f3,(k==3)*ti*f3,e*ti*late,ti*late,e*se*late,se*late,e*(w.typ==0)*aw*late,(w.typ==0)*aw*late,w.me*ti,ti]).sum(1)
                fe.seg=fe.seg+1
            O[T]=o; D=O[1:,:,:FEEL]-O[:T,:,:FEEL]; sd=D.reshape(-1,FEEL).std(0)+.003; fs=torch.where(body,.98*fs+.02*sd if up else sd,fs); free=(~Rs).float()
            if not womb:
                x=net.step(o,S,hold=True)[0]; Z[T]=torch.cat([o,x,fe.sees()],1); V=sc(Z)*rs; adv=torch.zeros(T,B,device=dev); g_=0.
                for t in range(T-1,-1,-1): g_=R[t]+GAM*V[t+1]-V[t]+GAM*LAM*g_; adv[t]=g_
                ret=adv+V[:T]; rs=.95*rs+.05*ret.std().clamp(min=.3); n=free.sum(); mu=(adv*free).sum()/n; adv=(adv-mu)/(((adv-mu)**2*free).sum()/n).sqrt().clamp(min=1e-6)
            Yd=((O[1:,:,:FEEL]-Od[...,:FEEL])/fs).clamp(-10,10); Yh=(D/fs).clamp(-10,10); kls=[]; fl=[]; still=(Rs&Df).float()      # in a stretch of rest only the sound is foreseen
        def fore(x,u,Y,st=None,d=None,rs_=None):
            y,far=net.both(x,u.clamp(-1,1)); z=F.smooth_l1_loss(y,Y,reduction='none'); b=z[...,body].mean(-1); ear=z[...,EAR].mean(-1); L=(b if st is None else b*(1-st)).mean()+2*ear.mean()
            if d is not None: mv=d*(1-st); off=((far-(y[...,EAR]-Y[...,EAR]).detach().abs())**2).mean(-1); L=L+(off*rs_).sum()/rs_.sum().clamp(min=1)*.5; fl.append(torch.stack([b.mean(),(ear*mv).sum()/mv.sum().clamp(min=1),(ear*st).sum()/st.sum().clamp(min=1),(ear*(1-d)).sum()/(1-d).sum()]).detach())
            return L
        for ep in range(EPO):
            for i in torch.randperm(B,device=dev,generator=g).chunk(PARTS):
                tr=lambda x: x[:,i].transpose(0,1); u=tr(U)
                if womb: x,m,_,_=net(tr(Od),Sb[i]); loss=2*((((m-u)**2).mean(-1)*(1-tr(Rs).float())).mean())+fore(x,u,tr(Yd),tr(still),tr(Df).float(),tr(Rs).float())
                else:
                    h=len(i)//2; x,m,l,_=net(torch.cat([tr(O[:T]),tr(Od)[:h]]),torch.cat([Sb[i],Sb[i[:h]]])); n=len(i); fr=free[:,i].T; nf=fr.sum().clamp(min=1); lp=logp(u,m[:n],l[:n]); k=torch.exp((lp-P[:,i].T).clamp(-5,5)); ad=adv[:,i].T; act=-(torch.min(k*ad,k.clamp(.8,1.2)*ad)*fr).sum()/nf; vl=((sc(Z[:T,i])-ret[:,i]/rs)**2).mean(); loss=act+.5*vl+.5*fore(x[:n],u,tr(Yh))+fore(x[n:],u[:h],tr(Yd)[:h],tr(still)[:h],tr(Df)[:h].float(),tr(Rs)[:h].float())
                    m0,l0=tr(Mm),tr(Ll); kl_=(l[:n]-l0+(torch.exp(2*l0)+(m0-m[:n])**2)/(2*torch.exp(2*l[:n]))-.5).sum(-1).mean(); loss=loss+beta*kl_; kls.append(kl_.detach())
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); nn.utils.clip_grad_norm_(sc.parameters(),1.); opt.step()
        kl=torch.stack(kls).mean().item() if kls else 0.
        if kls: beta=min(beta*1.5,100.) if kl>KLT*1.5 else max(beta/1.5,.03) if kl<KLT/1.5 else beta
        opt.param_groups[0]['lr']=LW*min(1,(up+1)/50) if womb else lr; up+=1; ears.append(torch.stack(fl).mean(0)); wins-=1; i=(wins<=0).nonzero()[:,0]
        if len(i): w.born(i); S=S.clone(); S[i]=0; wins[i]=life(len(i)); o=w.feel(); fe.fresh[i]=True; wo.u[i]=0
        if up%20==0:
            a=A.tolist(); f=lambda x: a[x]/max(a[x+1],1); el=torch.stack(ears).mean(0).tolist(); ears=[]; s=f'{(time.time()-t0)/60:5.1f} min {up}{" womb" if womb else ""} | because of me: tied {f(0):+.3f} (truth {f(4):.3f}) by itself {f(2):+.3f} none {f(6):+.3f} at rest {C[6].item()/max(C[7].item(),1):+.3f}, agree {corr(C.tolist()):.2f} | tired {f(8):.3f} effort {f(10):.3f} mobile {f(28):.2f} | aim after 6 s {f(12):.2f}; first 3 s: new {f(14):.2f} back {f(16):.2f} called {f(18):.2f} moved(old place) {f(20):.2f} | effort late: tied {f(22):.3f} by itself {f(24):.3f} none {f(26):.3f} | '+(f'tremble {torch.exp(Ll).mean().item():.2f} kl {kl:.3f} held {beta:.2f} ' if not womb else '')+f'foresee body {el[0]:.3f} ears stopped: moving {el[1]:.4f} still {el[2]:.4f}; open {el[3]:.4f} | {up*T*B/(time.time()-t0)/1e3:.0f}k/s'; print(s,flush=True); log.write(s+'\n'); log.flush(); A.zero_(); C.zero_()
        if up%100==0: torch.save(dict(net=net.state_dict(),rule=rule,kw=kw,up=up,seed=seed,fs=fs.cpu()),f'out/{name}.pt')
    torch.save(dict(net=net.state_dict(),rule=rule,kw=kw,up=up,seed=seed,fs=fs.cpu()),f'out/{name}.pt'); print('done',up,'updates',up*T*B/1e6,'million looks',up*T*B*DT/86400,'days of life')
if __name__=='__main__': os.makedirs('out',exist_ok=True); main()
