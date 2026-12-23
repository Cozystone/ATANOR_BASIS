"""D: what is it worth to find out which way one's own hands go? One who knows the wiring; one who remembers what each reach did and tries another when unsure; one who never notices; one who only repeats a reach that just paid."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I
torch.set_num_threads(5); K,A=I.K,I.A
for hid in (False,True):
    for way in ('knows','finds out','never notices','repeats what paid','rests'):
        n=1500; g=torch.Generator().manual_seed(5); I.Base.floor=0.; W=I.WORLDS['D'](n,g,hid); i=torch.arange(n); inv=W.wire.argsort(1); M=torch.full((n,A),-1); up=0.; hit=tot=0; last=torch.randint(0,A,(n,),generator=g); paid=torch.zeros(n,dtype=torch.bool)
        for t in range(I.L):
            W.sense(); want=W.best
            if way=='knows': a=inv[i,want]
            elif way=='never notices': a=want
            elif way=='rests': a=torch.full((n,),K)
            elif way=='repeats what paid': a=torch.where(paid,last,torch.randint(0,A,(n,),generator=g))
            else:
                known=(M==want[:,None]); un=(M<0).float()+1e-6; a=torch.where(known.any(1),known.float().argmax(1),torch.multinomial(un,1,generator=g)[:,0])
            e0=W.eff(a); pr=W.probe.clone(); r,e,ok,_,_=W.step(a); M[i,a]=e; last=a; paid=ok; up+=float((I.whole(W.store)*W.alive).mean())/I.L; hit+=int((ok&pr).sum()); tot+=int(pr.sum())
        print('exam ' if hid else 'lived',f'{way:20s} right {hit/tot:.2f} wholeness {up:.3f} alive {float(W.alive.float().mean()):.2f}',flush=True)
