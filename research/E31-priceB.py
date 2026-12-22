"""What is telling causes apart worth, in lived wholeness? Room B, three ways of living, for some costs of touching."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I
K=I.K; n=3000
def live(way,ef,dr,hid=False):
    g=torch.Generator().manual_seed(2); I.WB.effort=ef; I.WB.drain=dr; w=I.WB(n,g,hid); i=torch.arange(n); tot=torch.zeros(n); late=torch.zeros(n); d=1.; disc=torch.zeros(n); up=torch.zeros(n)
    for t in range(I.L):
        w.sense(); f=w.v.argmax(1); k=torch.full((n,),K); a={'answer':w.best,'touch':f,'rest':k,'guess':torch.randint(0,K,(n,),generator=g)}[way]; al=w.alive; r,*_=w.step(a); tot+=r; up+=I.whole(w.store)*al; disc+=r*10*.95**t
    return f"{float(up.mean())/I.L:.3f} alive {float(w.alive.float().mean()):.2f}"
for ef,dr in ((.02,.05),(.04,.05),(.06,.05),(.05,.03),(.08,.03),(.1,.02)):
    print(f"cost {ef} hunger {dr} | wholeness lived a beat:", ' | '.join(f"{w} {live(w,ef,dr)}" for w in ('answer','touch','rest','guess')),flush=True)
