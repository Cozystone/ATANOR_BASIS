import os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61',HUNGRY='D',HUNGER='2')
import torch, importlib.util, infant2 as I, flock as F
torch.set_num_threads(3); torch.manual_seed(0); p={k:v.float()[None] for k,v in torch.load('out/infbrief-unit_ADGHKNPR_81.pt',weights_only=True).items() if k!='eye'}; n=300
Z=F.live('unit',p,[{'N':n,'K':n,'P':n}],torch.Generator().manual_seed(7),harm=torch.ones(1),act=True); look,rest,felt,sound,a,lp0,V,R,M=Z[:9]
pr={k:v.clone().requires_grad_() for k,v in p.items()}; lg=F.fwd('unit',pr,look,rest,felt,sound,torch.zeros(1,3*n,F.HID['unit']))[1]; q=lg.softmax(3); lg.log_softmax(3)[...,3].mean().backward(); g=sum(float(v.grad.norm()**2) for v in pr.values() if v.grad is not None)**.5
print('FIRM',F.FIRM,'sum of outputs',float(lg.abs().sum()),'least act: min',float(q.min()),'gradient',round(g,3),'| felt a beat',[round(float((R[0][:,i*n:i*n+n]*M[0][:,i*n:i*n+n]).sum()/n*1),3) for i in range(3)],'beats lived',[round(float(M[0][:,i*n:i*n+n].sum()/n),1) for i in range(3)])
