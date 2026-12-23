"""Is a room drowned out when eight are learnt at once? For one infant, every room's push on the shared weights, split into choice / worth / forecast, with the nursery's own loss and one common yardstick.
For each room: raw size of its surprises (sd of advantage), its share of the whole push, and whether the whole step helps or hurts that room's own choices (cosine with an independent estimate of that room's choice push), now and if each room had its own yardstick.   python drown.py CHECKPOINT"""
import os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',GAM='.95')
import torch, flock as F, infant2 as I
torch.set_num_threads(5); f=sys.argv[1]; net='big' if '-big' in f else 'hebb'; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True).items() if k!='eye'}; KS='ADGHKNPR'; n=448; ks=[k for k in p]; trunk=[i for i,k in enumerate(ks) if not k.startswith(('val','act.2'))]
def lives(kind,seed):
    g=torch.Generator().manual_seed(seed); Z=F.live(net,p,[{kind:n}],g,harm=torch.ones(1),act=True); look,rest,felt,sound,a,lp0,V,R,M,_,_=Z; adv=torch.zeros_like(R); last=nv=torch.zeros(1,n)
    for t in reversed(range(F.L)):
        on=M[:,t+1] if t+1<F.L else torch.zeros(1,n); d=R[:,t]*10+F.GAM*nv*on-V[:,t]; last=d+F.GAM*.95*last*on; adv[:,t]=last; nv=V[:,t]
    return Z,adv
def push(Z,adv,mu,sd):
    look,rest,felt,sound,a,lp0,V,R,M,_,_=Z; pr={k:v.detach().requires_grad_() for k,v in p.items()}; _,lg,v,fo=F.fwd(net,pr,look,rest,felt,sound,torch.zeros(1,n,F.HID[net])); lp=lg.log_softmax(3).gather(3,a[...,None])[...,0]; c=M.sum(); out=[]
    for l in (-((lp-lp0).exp()*(adv-mu)/sd*M).sum()/c, .5*((v-adv-V)**2*M).sum()/c, ((fo.gather(3,a[...,None])[...,0]-R*10)**2*M).sum()/c):
        gr=torch.autograd.grad(l,[pr[k] for k in ks],retain_graph=True,allow_unused=True); out.append(torch.cat([(gr[i] if gr[i] is not None else torch.zeros_like(p[ks[i]])).flatten() for i in trunk]))
    return out
one,two={},{}
for k in KS: one[k]=lives(k,11); two[k]=lives(k,77)
st={k:(float((A*Z[8]).sum()/Z[8].sum()),0) for k,(Z,A) in one.items()}; own={k:float((((A-st[k][0])**2*Z[8]).sum()/Z[8].sum()).sqrt()) for k,(Z,A) in one.items()}
import json; H=json.load(open(f'out/{f}.json'))[-1]; sh=F.shares(KS,{k:F.gap(H,k) for k in KS}); w={k:v/sum(sh.values()) for k,v in sh.items()}
mu=sum(w[k]*st[k][0] for k in KS); sd=(sum(w[k]*(own[k]**2+(st[k][0]-mu)**2) for k in KS))**.5
now={k:push(*one[k],mu,sd) for k in KS}; test={k:push(*two[k],mu,sd)[0] for k in KS}; cos=lambda a,b: float(torch.nn.functional.cosine_similarity(a,b,0))
whole=sum(w[k]*sum(now[k]) for k in KS); choice=sum(w[k]*now[k][0] for k in KS); even=sum(w[k]*(now[k][0]*sd/own[k]) for k in KS); evenw=even+sum(w[k]*(now[k][1]+now[k][2])/own[k]**2 for k in KS)
print(f"{f}  whole push {float(whole.norm()):.2f} (cut to 1 above 1); common yardstick {sd:.3f}\n room  lives  surprise  choice/worth/forecast push  | cos with the room's own choice push: itself, whole step, choices only, own yardstick, own yardstick everywhere")
for k in KS: print(f"  {k}   {w[k]:.2f}   {own[k]:.3f}    {float((w[k]*now[k][0]).norm()):.3f} {float((w[k]*now[k][1]).norm()):.3f} {float((w[k]*now[k][2]).norm()):.3f}     | {cos(now[k][0],test[k]):+.2f}  {cos(whole,test[k]):+.2f}  {cos(choice,test[k]):+.2f}  {cos(even,test[k]):+.2f}  {cos(evenw,test[k]):+.2f}")
