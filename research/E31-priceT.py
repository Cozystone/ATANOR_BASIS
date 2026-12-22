import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I, rooms3
K=I.K; n=3000
def go(way,hid=False):
    g=torch.Generator().manual_seed(1); w=rooms3.WT(n,g,hid); my=torch.full((n,),99); up=0.; k=torch.full((n,),K); hit=tot=0
    for t in range(I.L):
        w.sense(); f=w.food; a=w.best if way=='answer' else torch.where(my>=way,f,k); ripe=w.since>=w.tau; my=torch.where((a==f)&ripe,0,my+1); _,_,ok,p,_=w.step(a); up+=float((I.whole(w.store)*w.alive).mean())/I.L; hit+=int((ok&p).sum()); tot+=int(p.sum())
    return f'{up:.3f} alive {float(w.alive.float().mean()):.2f}'
print('T wholeness: knows when',go('answer'),*(f'| waits {k}: {go(k)}' for k in (0,6,10,12,14)))
