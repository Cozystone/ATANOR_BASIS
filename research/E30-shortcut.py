"""Can a world be solved without the ability it is for? Best guess from looks alone (H), from wins and losses alone (G)."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I
from collections import Counter
print('families told', len(I.QUAD[False]), 'held', len(I.QUAD[True]))
for hid in (False, True):
    n=60000; g=torch.Generator().manual_seed(1); w=I.WH(n,g,hid); w.sense(); N=w.names; b=w.best
    same=N[:,:,None]==N[:,None]; sig=(same.sum(2)-1)                       # n x 3 x (shape shares, skin shares)
    held=((N.sum(2))%3==0).long(); key=torch.cat([sig,held[...,None]],2)     # + is it a held-out look
    C={}
    for k,z in zip(key.tolist(), b.tolist()): C.setdefault(tuple(sorted(map(tuple,k))),Counter())[tuple(k[z])]+=1
    best=sum(max(c[d]/k.count(d) for d in c) for k,c in C.items())/n
    one=Counter(map(tuple,N[torch.arange(n),b].tolist())); al=Counter(map(tuple,N.view(-1,2).tolist())); r=[one[k]/al[k] for k in al]
    print('H', 'hidden' if hid else 'met', 'looks alone', round(best,3), 'one look: food share', round(min(r),3), round(max(r),3), 'word fits', round(float((I.HELD[(N[torch.arange(n),b]*torch.tensor([6,1])).sum(1)]).float().mean()),2))
for hid in (False, True):
    n=20000; g=torch.Generator().manual_seed(2); w=I.WG(n,g,hid); sc=torch.zeros(n,w.m); hit=tot=0
    for t in range(I.L):
        w.t=t; w.sense(); idx=(w.look[:,:,None]-w.base[:,None]).abs().sum(3).argmin(2); empty=w.look.abs().sum(2)==0; q=sc.gather(1,idx)+torch.rand(n,3)*1e-3; q[empty]=-99; a=q.argmax(1); p=w.probe; hit+=int(((a==w.best)&p).sum()); tot+=int(p.sum())
        win=w.v.argmax(1); lose=w.v.argmin(1); sc[w.i,idx[w.i,win]]+=1; sc[w.i,idx[w.i,lose]]-=1
    print('G','hidden' if hid else 'met','wins minus losses alone',round(hit/tot,3),'probes per life',round(tot/n,2))
