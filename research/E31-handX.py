"""Mixed rooms, only the hands swapped: right (t>=24) when the good place answers to one of the first three acts, and when it answers to the fourth (the one that rests elsewhere).   python handX.py CKPT NET"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I, roomsX as R
torch.set_num_threads(3); p={k:v.float()[None] for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; I.Base.floor=.2; n=1500; log=[]
R.WX.start=R.Wx.start=lambda s:s.set(torch.tensor([[0,0,1,0]]).expand(s.n,4)); st=I.Base.step
def step(s,a): o=st(s,a); log.append(((s.wire==s.best[:,None]).long().argmax(1),a,o[2])); return o
R.WX.step=step; F.live(sys.argv[2],p,[{'X':n}],torch.Generator().manual_seed(4)); need,a,ok=[torch.stack(x)[24:] for x in zip(*log)]; f=need==3
print(sys.argv[1],'good place on the first three acts',round(float(ok[~f].float().mean()),2),'| on the fourth',round(float(ok[f].float().mean()),2),'| share of beats it is the fourth',round(float(f.float().mean()),2),'| fourth act used',round(float((a==3).float().mean()),3),flush=True)
