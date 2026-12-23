"""A: in which kind of life does it fail? Exam form, fed. By what decides the food in this life: the thing itself / its place; with or without the lamp turning the rule; right after beat 20; and by how long since the last change.   python handA.py CHECKPOINT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(4); f=sys.argv[1]; net='hebb' if ('hebb' in f or f[0]=='B') else 'gru'; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True,map_location='cpu').items() if k!='eye'}; n=2400; keep={}
C=I.WORLDS['A']; old=C.sense; rec=[]
def sense(s): old(s); keep['w']=s.w; rec.append(s.w.st.clone())
C.sense=sense; I.Base.floor=.2; Z=F.live(net,p,[{'A':n}],torch.Generator().manual_seed(4),True); I.Base.floor=0.; C.sense=old
ok,pr=Z[9][0],Z[10][0]>0; st=torch.stack(rec); b=keep['w'].b; since=torch.zeros_like(st); 
for t in range(1,64): since[t]=torch.where(st[t]!=st[t-1],0,since[t-1]+1)
r=lambda m: f'{float(ok[m&pr].mean()):.2f}' if int((m&pr).sum())>60 else ' -  '; L=lambda x: x[None].expand(64,n); pl,la=b['place'],b['lamp']; ch=(st[1:]!=st[:-1]).sum(0).float()
print(f"{f:28s} all {r(pr)} | by the thing: plain {r(L(~pl&~la))}, lamp turns it {r(L(~pl&la))} | by the place: plain {r(L(pl&~la))}, lamp turns it {r(L(pl&la))} | looks since the last change 0 {r(since==0)} 1 {r(since==1)} 2 {r(since==2)} 3-5 {r((since>2)&(since<6))} 6+ {r(since>5)} | changes a life {float(ch.mean()):.1f}",flush=True)
