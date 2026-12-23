"""A diagnosis by touching weights (idea from Weight-Space Programming, 12-23): on a COPY, thrown away afterwards, make the fourth act more wanted by a constant. If right rises where the fourth act is needed, knowledge is there and only the wish is missing.   python lift.py CKPT NET C"""
import os,sys; pass
import torch, flock as F, infant2 as I, roomsX as R
torch.set_num_threads(1); p={k:v.float()[None].cuda() for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; c=float(sys.argv[3]); old=F.fwd
def fwd(*a):
    h,lg,*r=old(*a); lg=lg.clone(); lg[...,3]+=c; return (h,lg,*r)
F.fwd=fwd; I.Base.floor=.2; n=8192; log=[]; st=I.Base.step
def step(s,a): need=(s.wire==s.best[:,None]).long().argmax(1); has=(s.wire[:,3]<3); o=st(s,a); log.append((need,a,o[2],o[1]==3)); return o
R.WX.step=step; R.Wh.start=lambda s:s.set(torch.tensor([[0,0,1,1]],device=F.DEV).expand(s.n,4)); F.live(sys.argv[2],p,[{'h':n}],torch.Generator(F.DEV).manual_seed(int(sys.argv[4]))); need,a,ok,e=[torch.stack(x)[24:] for x in zip(*log)]; m=lambda x:round(float(x.float().mean()),4)
print(sys.argv[1][-4:],'lift',c,'| right',m(ok),'| when the 4th is needed',m(ok[need==3]),'| otherwise',m(ok[need<3]),'| 4th used when needed',m((a==3)[need==3]),'when not',m((a==3)[need<3]),flush=True)
