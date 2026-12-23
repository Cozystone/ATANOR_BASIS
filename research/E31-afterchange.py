"""A, exam form at the old hunger: in the first five looks after the rule changed, what does the infant do? right / the thing (or place) that was food before the change / another wrong one / rests; and how much it rests or repeats when nothing has changed for long.   python afterchange.py CHECKPOINT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(3); f=sys.argv[1]; net='gru' if '-gru' in f else 'hebb'; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True,map_location='cpu').items() if k!='eye'}; n=2400; K=I.K
C=I.WORLDS['A']; old=C.sense; best=[]; st=[]
def sense(s): old(s); best.append(s.best.clone()); st.append(s.w.st.clone()); slot.append(s.w.slot.clone()); keep['w']=s.w
slot=[]; keep={}; C.sense=sense; I.Base.floor=.2; Z=F.live(net,p,[{'A':n}],torch.Generator().manual_seed(4),True); I.Base.floor=0.; C.sense=old
a,ok,pr=Z[4][0],Z[9][0]>0,Z[10][0]>0; st,slot=torch.stack(st),torch.stack(slot); pl=keep['w'].b['place'][None].expand(64,n); i=torch.arange(n)
what=torch.where(pl,a.clamp(max=K-1),slot.gather(2,a.clamp(max=K-1)[...,None])[...,0]); since=torch.zeros_like(st); prev=torch.full((n,),-1); lastgood=torch.full((n,),-1); was=[]
for t in range(64):
    if t: ch=st[t]!=st[t-1]; since[t]=torch.where(ch,0,since[t-1]+1); prev=torch.where(ch,lastgood,prev)
    was.append(prev.clone()); lastgood=torch.where(ok[t]&(a[t]<K),what[t],lastgood)
was=torch.stack(was); rest=a==K; same=(what==was)&~rest&~ok; 
def row(m): m=m&pr&(was>=0); c=m.sum().clamp(min=1); return f'right {float((ok&m).sum()/c):.2f} old food {float((same&m).sum()/c):.2f} other wrong {float((~ok&~same&~rest&m).sum()/c):.2f} rests {float((rest&~ok&m).sum()/c):.2f}'
print(f'{f:22s} 0-5 looks after: {row(since<6)} | later: {row(since>5)}',flush=True)
