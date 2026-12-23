"""Room N: what each plain way of living earns while harm is still growing.   python priceN.py"""
import os; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61')
import torch, infant2 as I, rooms4
from infant2 import K
n=3000
def go(way,h):
    w=rooms4.WN(n,torch.Generator().manual_seed(1),False); w.harm=torch.full((n,),h); up=0.; my=torch.full((n,),99)
    for t in range(I.L):
        w.sense(); f=w.food; k=torch.full((n,),K); a=w.best if way=='answer' else f if way=='touch' else torch.where(my>=way,f,k); ripe=w.since>=w.tau; my=torch.where((a==f)&ripe,0,my+1); up+=float(w.step(a)[0].mean())
    return f'{up:+.3f} (alive {float(w.alive.float().mean()):.2f})'
for h in (0.,.15,.3,.5,.75,1.): print('harm',h,'| always touch',go('touch',h),'| wait 5',go(5,h),'| wait 10',go(10,h),'| knows',go('answer',h),flush=True)
