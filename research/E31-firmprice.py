"""What does the bounded strength cost a being who knows the room and is as sure as it can be? Each beat it slips to another act with chance 3 e."""
import os; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61')
import torch, flock as F, infant2 as I
n=2000
for e in (0.,.0025,.007):
    out=[]
    for k in 'AHKNPR':
        g=torch.Generator().manual_seed(1); w=I.WORLDS[k](n,g,True); up=0.
        for t in range(I.L):
            w.sense(); b=w.best; b=torch.where(b>3,3,b)
            if hasattr(w,'wire'): b=w.wire.argsort(1)[w.i,b]
            a=torch.where(torch.rand(n,generator=g)<4*e,torch.randint(0,4,(n,),generator=g),b); up+=float(w.step(a)[0].mean())
        out.append(f'{k} {up:+.3f} alive {float(w.alive.float().mean()):.2f}')
    print('each other act',e,'|',' | '.join(out),flush=True)
