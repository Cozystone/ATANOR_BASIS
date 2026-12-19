"""Report pair-averaged ranks, strict flips and island bootstrap uncertainty."""
import numpy as np
from pathlib import Path
d=np.genfromtxt(Path(__file__).parent/'handoff/transfer.csv',delimiter=',',names=True).view(np.recarray)
r=np.random.default_rng(712)
weights=r.multinomial(128,np.ones(128)/128,2000)
def interval(a,x):
    ids=a.island.astype(int)
    q=weights@np.bincount(ids,x,minlength=128)/(weights@np.bincount(ids,minlength=128)).clip(1)
    return np.round([x.mean(),*np.quantile(q,[.025,.975])],4)
def report(a):
    o=a.old_c-a.old_p
    n=a.new_c-a.new_p
    rank=a.rank_p-a.rank_c
    nrank=a.nrank_p-a.nrank_c
    s=a.sel_c-a.sel_p
    t=a.nsel_c-a.nsel_p
    print(len(a),'old/new rank',round(rank.mean(),2),interval(a,nrank),'shift',interval(a,nrank-rank),'sel pp',round(s.mean()*100,2),interval(a,100*t),'shift',interval(a,100*(t-s)),'flip',sum((o>0)&(n<0)),sum((o<0)&(n>0)),'rep',int(a.to_win.sum()),int(a.to_loss.sum()),'history',interval(a,(a.shuffle_c-a.new_c)-(a.shuffle_p-a.new_p)))
for j in range(5):
    print(j,end=' ')
    report(d[d.event==j])
for p,c in sorted(set(zip(d.parent_mask,d.child_mask))):
    if p!=c:
        print(int(p),int(c),end=' ')
        report(d[(d.parent_mask==p)&(d.child_mask==c)])
for k in 'zero x y_memory res_memory fixed online r_zero r_x r_y r_res r_fixed r_online'.split():
    print(k,d[k].mean(),(d[k]<=128).mean())
print('online vs fixed',interval(d,d.fixed-d.online))
for k in ['new_p','new_c']:
    print(k,d[k].min(),sum(d[k]<d.zero),sum(d[k]<d.x))

d=np.genfromtxt(Path(__file__).parent/'handoff/first.csv',delimiter=',',names=True).view(np.recarray)
for j in (5,6):
    print(j,end=' ')
    report(d[d.event==j])
