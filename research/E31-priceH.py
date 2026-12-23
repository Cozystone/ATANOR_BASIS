"""Rooms h (hands swapped) and l (plain hands): what plain habits earn. knowing hands / knowing worths apart and together.   python priceH.py"""
import os; os.environ.update(CUDA_VISIBLE_DEVICES='-1')
import torch, infant2 as I, roomsX as R
n=3000; i=torch.arange(n)
for room in ('h','l'):
    for way in ('any act','always the fourth','the fourth, another if it leads nowhere','worths only, hands taken as plain','hands only, any thing but the blank','both'):
        g=torch.Generator().manual_seed(3); w=I.WORLDS[room](n,g,True); inv=w.wire.argsort(1); up=0.; ok=[]
        for t in range(I.L):
            w.sense(); r=torch.randint(0,4,(n,),generator=g); blank=w.look.abs().sum(2)<1e-6
            thing=(torch.rand(n,3,generator=g)-9*blank.float()).argmax(1)
            a={'any act':r,'always the fourth':torch.full((n,),3),'the fourth, another if it leads nowhere':torch.where(w.wire[:,3]==3,0,3),'worths only, hands taken as plain':w.best,'hands only, any thing but the blank':inv[i,thing],'both':inv[i,w.best]}[way]
            d,_,hit,pr,_=w.step(a); up+=float(d.mean()); 
            if t>=24: ok.append(float(hit[pr].float().mean()) if pr.any() else 0.)
        print(room,f'{way:42s} earns {up:+.3f}  right {sum(ok)/len(ok):.2f}  alive {float(w.alive.float().mean()):.2f}',flush=True)
