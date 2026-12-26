"""What does a walker that cares nothing for the new score on 'new over old'?  Food at once when hungry, else over empty cells: ahead with weight k, sideways 1."""
import sys; sys.path[:0]=['.']; import torch, roomE_field as R; from roomE_field import *
for k in (0.,1.,2.,5.,1e6):
    w=We(4000,torch.Generator(device=DEV).manual_seed(5),False); w.floor=.2
    for t in range(256):
        w.sense(); e=(w.kind==4).float()*torch.tensor([1.,k,1.],device=DEV); e=torch.where((e.sum(1)>0)[:,None],e,(w.kind==4).float()); go=e.sum(1)>0; a=torch.where(go,torch.multinomial(e+1e-9,1,generator=w.g)[:,0],3); eat=w.any&(w.store<.75); a=torch.where(eat,w.best,a); w.step(a)
    print('ahead weighed',k,'| new over old %.2f'%(w.stat['cross_new'].sum()/w.stat['cross'].sum()).item(),'| side %.3f'%(w.stat['side_new'].sum()/w.stat['side'].sum()).item(),'| cells %.0f'%w.stat['cells'].mean().item(),flush=True)
