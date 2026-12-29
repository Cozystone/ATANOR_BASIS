"""A quick bench for the womb time only: how soon does a net learn, inside a life, which movement goes with which sound?  No choosing, no value: the body moves by itself and the net foresees.
It prints how well the sound is foreseen with ears stopped, as the share of the avoidable error that is gone: 0 = as good as knowing only how loud things are on the whole, 1 = as good as being told everything (which limb, which bell, the swing itself).
python wombtest.py NAME MINUTES [key=value ...]   (rule, h, deep, heads, B, lr, seed, calm, T; tell=1: a ruler that is told which joints hold the string and which bell it is)"""
import sys,time,torch,torch.nn.functional as F
A=dict(x.split('=') for x in sys.argv[3:]); NAME,MIN=sys.argv[1],float(sys.argv[2]); sys.argv=['x','a','lay','1','1']
import rear
from light import *
from net import Brain
g_=lambda k,d: type(d)(A.get(k,d))
B,T,lr=g_('B',1536),g_('T',64),g_('lr',1e-3); seed=g_('seed',1); torch.manual_seed(seed); dev='cuda'; g=torch.Generator(dev).manual_seed(seed+1); w=Light(B,seed*1000+7)
if 'calm' in A: w.calm=float(A['calm']); w.born(w.i)
TELL=g_('tell',0); XN=NO+32*(TELL>0); told=lambda: torch.cat([w.part_,w.tone*(w.typ>0)[:,None]],1) if TELL==1 else torch.cat([Ta.C/(Ta.C.norm(dim=1,keepdim=True)+.02),Ta.tone],1)
class Ta:      # a ruler: a plain tally kept by hand since the string was tied, of how each joint's recent movement goes with the loudest band; and the mean sound
    e_=me=C=torch.zeros(B,16,device=dev); m1=n=torch.zeros(B,1,device=dev); tone=torch.zeros(B,NE,device=dev)
    def add():
        z=(w.since<=1)[:,None]; Ta.e_=.75*Ta.e_+.25*w.go; h=w.hear.max(1)[0][:,None]; Ta.n=torch.where(z,0,Ta.n)+1; Ta.m1=torch.where(z,0,Ta.m1); Ta.me=torch.where(z,0,Ta.me); Ta.C=torch.where(z,0,Ta.C); ds=h-Ta.m1; Ta.m1=Ta.m1+ds/Ta.n; de=Ta.e_-Ta.me; Ta.me=Ta.me+de/Ta.n; Ta.C=Ta.C+(h-Ta.m1)*de; Ta.tone=torch.where(z,0,Ta.tone); Ta.tone=Ta.tone+(w.hear-Ta.tone)/Ta.n
net=Brain(A.get('rule','lay'),h=g_('h',160),deep=g_('deep',3),heads=g_('heads',4),no=XN,feel=FEEL,trace=g_('trace',1)).to(dev); opt=torch.optim.Adam(net.parameters(),lr=lr,eps=1e-5,betas=(.9,g_('b2',.999))); o=w.start(); S=net.born(B,dev); wo=rear.Womb(B,dev,g); fe=rear.Felt(net,B,dev,g); fs=torch.ones(FEEL,device=dev)*.1; fs[EAR]=rear.UE; body=torch.ones(FEEL,dtype=torch.bool,device=dev); body[EAR]=False
life=lambda k: torch.randint(20,49,(k,),device=dev,generator=g); wins=(life(B)*torch.rand(B,device=dev,generator=g)).long()+1; t0=time.time(); up=0; acc=[]; EPO=g_('EPO',2); PARTS=g_('PARTS',6); EW=g_('EW',2.); steps=0
print(NAME,A,'links',sum(p.numel() for p in net.parameters()),flush=True); nxt=.5
while time.time()-t0<MIN*60:
    O,Od=torch.empty(T+1,B,NO,device=dev),torch.empty(T,B,NO,device=dev); Tl=torch.zeros(T,B,32,device=dev); U=torch.empty(T,B,16,device=dev); Df,Rs,Ti=[torch.zeros(T,B,dtype=torch.bool,device=dev) for _ in range(3)]; Tr=torch.empty(T,B,NE,device=dev)
    with torch.no_grad():
        for t in range(T):
            held=o[:,-NJ:]; fe.begin(o); O[t]=o; Hd=told() if up+t==0 else torch.where((fe.deaf&(fe.seg>0))[:,None],Hd,told()); Tl[t]=Hd;      # in a stretch with stopped ears the ruler too is told only what was known at its beginning
            Od[t]=fe.practise(o); Df[t]=fe.deaf&(fe.seg>0); Rs[t]=fe.rest; a=torch.where(fe.rest[:,None],held,wo.go()); wo.u=a; U[t]=a; o,_,_=w.step(a,turn=t%4==0); Ti[t]=w.typ==1; TELL==2 and Ta.add(); fe.seg=fe.seg+1; Tr[t]=w.sound(w.me*(w.typ==1)+w.al[w.pal]*(w.typ==2))-0*o[:,EAR]      # what could be known: the string's swing (or the other's), without wind and strays
        O[T]=o; D=O[1:,:,:FEEL]-O[:T,:,:FEEL]; sd=D.reshape(-1,FEEL).std(0)+.003; fs=torch.where(body,.98*fs+.02*sd if up else sd,fs); Yd=((O[1:,:,:FEEL]-Od[...,:FEEL])/fs).clamp(-10,10); still=(Rs&Df).float()
    S2=torch.empty_like(S)
    for ep in range(EPO):
        for i in torch.randperm(B,device=dev,generator=g).chunk(PARTS):
            tr=lambda x: x[:,i].transpose(0,1); x,_,_,Z=net(torch.cat([tr(Od),tr(Tl)],-1) if TELL else tr(Od),S[i]); z=F.smooth_l1_loss(net.foresee(x,tr(U)),tr(Yd),reduction='none'); b=z[...,body].mean(-1); ear=z[...,EAR].mean(-1); st,d,ti=tr(still),tr(Df).float(),tr(Ti).float(); loss=(b*(1-st)).mean()+2*ear.mean()+(EW-2)*(ear*d).mean(); steps+=1; opt.param_groups[0]['lr']=lr*min(1,(steps+1)/400); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
            with torch.no_grad(): mv=d*(1-st)*ti; Y=tr(O[1:])[...,EAR]; best=F.smooth_l1_loss(tr(Tr)/rear.UE,Y/rear.UE,reduction='none').mean(-1); acc.append(torch.stack([(ear*mv).sum(),(best*mv).sum(),mv.sum(),(ear*st).sum(),st.sum(),(ear*(1-d)).sum(),(1-d).sum(),b.mean()*mv.sum()]))
    with torch.no_grad():      # the links at the end of the stretch, as they are when it hears
        for i in torch.arange(B,device=dev).chunk(PARTS): S2[i]=net((torch.cat([O[:T,i],Tl[:,i]],-1) if TELL else O[:T,i]).transpose(0,1),S[i])[3]
    S=S2; up+=1; wins-=1; i=(wins<=0).nonzero()[:,0]
    if len(i): w.born(i); S[i]=0; wins[i]=life(len(i)); o=w.feel(); fe.fresh[i]=True; wo.u[i]=0
    if (time.time()-t0)/60>=nxt: a=torch.stack(acc).sum(0).tolist(); acc=[]; nxt+=.5; print(f'{(time.time()-t0)/60:4.1f} min {up:4d} ({steps/1000:.1f}k steps) | ears stopped, tied, moving {a[0]/a[2]:.4f} (all told {a[1]/a[2]:.4f}) still {a[3]/a[4]:.4f} open {a[5]/a[6]:.4f} body {a[7]/a[2]:.3f} | {up*T*B/(time.time()-t0)/1e3:.0f}k/s',flush=True)
torch.save(dict(net=net.state_dict(),rule=A.get('rule','lay'),kw={k:int(A[k]) for k in('h','deep','heads','trace') if k in A},up=up,seed=seed,fs=fs.cpu()),f'out/w_{NAME}.pt')
