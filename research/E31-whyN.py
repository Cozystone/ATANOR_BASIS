"""Room N: how sure each infant is of its acts, how it acts, and its worth against acting by the best.   python whyN.py CKPT NET"""
import os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61')
import torch, flock as F
from infant2 import L
torch.set_num_threads(4); net=sys.argv[2]; p={k:v.float()[None] for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; n=500
Z=F.live(net,p,[{'N':n,'G':n}],torch.Generator().manual_seed(7),harm=torch.ones(1),act=True); look,rest,felt,sound,a,lp0,V,R,M,_,_=Z
_,lg,v,fo=F.fwd(net,p,look,rest,felt,sound,torch.zeros(1,2*n,F.HID[net])); q=lg.softmax(3); H=-(q*q.clamp_min(1e-9).log()).sum(3)
for nm,s in (('G',slice(0,n)),('N',slice(n,2*n))):
    m=M[0][:,s]; f=lambda x:round(float((x*m).sum()/m.sum()),3); bl=look[0][:,s].abs().sum(3)<1e-6; rst=(a[0][:,s]==3).float()
    print(sys.argv[1],nm,'unsure (nats, 1.39 is pure chance)',f(H[0][:,s]),'share of beats nearly sure',f((q[0][:,s].amax(2)>.99).float()),'rests',f(rst),'chance of resting when it does not',f'{float((q[0][:,s][...,3]*m*(1-rst)).sum()/(m*(1-rst)).sum()):.5f}','beats lived',round(float(m.sum()/n),1),'felt a beat',f(R[0][:,s]*10),flush=True)
