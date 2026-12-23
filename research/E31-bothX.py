"""Room h (the lamp turns worths, hands swapped): of beats t>=24, what is touched (good, bad, blank), and right when the good place needs the fourth act.   python bothX.py CKPT NET"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I, roomsX as R
torch.set_num_threads(3); p={k:v.float()[None] for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; I.Base.floor=.2; n=1500; log=[]; st=I.Base.step
def step(s,a): v=s.v[s.i,s.eff(a).clamp(max=2)]*(s.eff(a)<3); need=(s.wire==s.best[:,None]).long().argmax(1); lit=s.lamp.clone(); o=st(s,a); log.append((v,need,a,o[2],lit)); return o
R.WX.step=step; F.live(sys.argv[2],p,[{'h':n}],torch.Generator().manual_seed(4)); v,need,a,ok,lit=[torch.stack(x)[24:] for x in zip(*log)]; m=lambda x:round(float(x.float().mean()),2); f=need==3
print(sys.argv[1],'touches good',m(v>0),'bad',m(v<0),'blank or rest',m(v==0),'| good among good and bad',round(float((v>0).float().sum()/(v!=0).float().sum()),2),'lamp off',round(float(((v>0)&(lit==0)).float().sum()/((v!=0)&(lit==0)).float().sum()),2),'on',round(float(((v>0)&(lit==1)).float().sum()/((v!=0)&(lit==1)).float().sum()),2),'| needs fourth',m(ok[f]),'others',m(ok[~f]),'fourth used',m(a==3),flush=True)
