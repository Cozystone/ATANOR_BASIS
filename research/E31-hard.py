"""Has an act died out? For every room: share of beats rested, the chance of resting on beats it does not rest, and of the least likely act anywhere (median over beats).   python hard.py CKPT NET"""
import os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61',HUNGRY='D',HUNGER='2')
import torch, flock as F
torch.set_num_threads(3); net=sys.argv[2]; p={k:v.float()[None] for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; n=250; ks='ADGHKNPR'
Z=F.live(net,p,[{k:n for k in ks}],torch.Generator().manual_seed(7),harm=torch.ones(1),act=True); look,rest,felt,sound,a,lp0,V,R,M,_,_=Z
_,lg,v,fo=F.fwd(net,p,look,rest,felt,sound,torch.zeros(1,8*n,F.HID[net])); q=lg.softmax(3); out=[]
for i,k in enumerate(ks):
    s=slice(i*n,i*n+n); m=M[0][:,s]; r=(a[0][:,s]==3).float(); w=m*(1-r); out.append(f"{k} rests {float((r*m).sum()/m.sum()):.2f} may {float((q[0][:,s][...,3]*w).sum()/w.sum().clamp(min=1)):.4f} lives {float(m.sum()/n):.0f}")
print(sys.argv[1],' | '.join(out),flush=True)
