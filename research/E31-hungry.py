"""Where does each room stop paying? One who does the best thing with chance q at each beat, and otherwise rests (or, second line, does something else at random): mean wholeness in the reared form. A room that pays the same for .7 as for 1.0 lets an infant settle.   python goodenough.py ROOMS"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(4); K,A=I.K,I.A; Q=(.5,.6,.7,.8,.9,1.)
HD=float(sys.argv[2])
for k in sys.argv[1]:
    for miss in ('rests','random'):
        out=[]
        for q in Q:
            n=1500; g=torch.Generator().manual_seed(5); I.Base.floor=0.; W=I.WORLDS[k](n,g,False); W.drain=W.drain*HD; up=0.; i=torch.arange(n); inv=W.wire.argsort(1) if hasattr(W,'wire') else None
            for t in range(I.L):
                W.sense(); w=torch.where(torch.rand(n,generator=g)<q,W.best,torch.full((n,),K) if miss=='rests' else torch.randint(0,A,(n,),generator=g)); W.step(inv[i,w] if inv is not None else w); up+=float((I.whole(W.store)*W.alive).mean())/I.L
            out.append(up)
        print('hunger x',HD,k,f'otherwise {miss:7s}',' '.join(f'{q:.1f}:{u:.3f}' for q,u in zip(Q,out)),f'| worth of going .8 -> 1.0: {out[5]-out[3]:+.3f}',flush=True)
