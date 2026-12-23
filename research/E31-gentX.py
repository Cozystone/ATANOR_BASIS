"""The lamp always means; right (t>=24) with plain hands and with swapped hands, lamp off and on, and when the good place needs the fourth act.   python gentX.py CKPT NET"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I, roomsX as R
torch.set_num_threads(3); p={k:v.float()[None] for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; I.Base.floor=.2; n=1500; out=[]; st=I.Base.step
for hand in (0,1):
    log=[]
    def step(s,a): v=s.v[s.i,s.eff(a).clamp(max=2)]*(s.eff(a)<3); need=(s.wire==s.best[:,None]).long().argmax(1); lit=s.lamp.clone(); o=st(s,a); log.append((v,need,a,o[2],lit)); return o
    R.WX.step=step; R.Wh.start=lambda s:s.set(torch.tensor([[0,0,hand,1]]).expand(s.n,4)); F.live(sys.argv[2],p,[{'h':n}],torch.Generator().manual_seed(4)); v,need,a,ok,lit=[torch.stack(x)[24:] for x in zip(*log)]; m=lambda x:round(float(x.float().mean()),2); T=v!=0
    out.append(f"{'swapped' if hand else 'plain'} hands: right {m(ok)}, good among good and bad lamp off {m(v[T&(lit==0)]>0)} on {m(v[T&(lit==1)]>0)}, blank {m(~T)}"+(f", needs fourth {m(ok[need==3])}, fourth used {m(a==3)}" if hand else ''))
print(sys.argv[1],' | '.join(out),flush=True)
