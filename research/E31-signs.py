"""Lives with only the sign piece on. right by which sign means something, and the same when that sign is held still all life (then the plain way is enough): shows whether the infant can tie a sign to a worth at all.   python signs.py CKPT NET"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I, roomsX as R
torch.set_num_threads(3); p={k:v.float()[None] for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; I.Base.floor=.2; mix=torch.tensor([[l,0,0,s] for l in (0,1) for s in (0,1,2,3)]).repeat_interleave(150,0); n=len(mix); R.WX.start=R.Wx.start=lambda s:s.set(mix)
old=R.WX.sense; out=[]
for still in (0,1):
    def sense(s):
        old(s); s.probe=torch.full((s.n,),s.t>=24)
    if still:
        rr=R.WX.ri
        def ri(s,k,*z):
            x=rr(s,k,*z)
            if z==(s.n,3): s.f0=x if s.t==0 else s.f0; return s.f0
            return x
        R.WX.ri=ri
    R.WX.sense=sense; Z=F.live(sys.argv[2],p,[{'X':n}],torch.Generator().manual_seed(4)); a=Z[9][0][24:].mean(0).view(2,4,150).mean(2); out.append(' '.join(f"{nm} {float(a[0,j]):.2f} {float(a[1,j]):.2f}" for j,nm in enumerate(('none','lamp','word1','word2'))))
print(sys.argv[1],'| signs flicker (look off, on):',out[0],'| signs held still:',out[1],flush=True)
