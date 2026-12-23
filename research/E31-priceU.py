"""D: is two places out of three good enough to live on? Reaches one, two or all three places rightly; for the rest it reaches as if its hands were straight, or rests."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I, roomsU
torch.set_num_threads(5); K,A=I.K,I.A
for drain in (.08,.10,.12):
    for miss in ('straight','rests'):
        out=[]
        for m in (0,1,2,3):
            n=3000; g=torch.Generator().manual_seed(5); I.Base.floor=0.; W=I.WORLDS['U'](n,g,False); roomsU.WU.sharp=drain; i=torch.arange(n); inv=W.wire.argsort(1); can=torch.rand(n,K,generator=g).argsort(1)<m; up=0.
            for t in range(I.L): W.sense(); w=W.best; a=torch.where(can[i,w],inv[i,w],w if miss=='straight' else inv[:,K]); W.step(a); up+=float((I.whole(W.store)*W.alive).mean())/I.L
            out.append(f'{m} places {up:.3f} (alive {float(W.alive.float().mean()):.2f})')
        print(f'hunger {drain:.2f}, otherwise {miss:8s}:',' | '.join(out),flush=True)
