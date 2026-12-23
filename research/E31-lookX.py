"""Which pieces of the mixed rooms has the infant begun to learn? Reared mixes, nobody starves; right after beat 24, by piece, and the same with the memory wiped.   python lookX.py CKPT NET"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I, roomsX as R
torch.set_num_threads(3); p={k:v.float()[None] for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; I.Base.floor=.2; mix=R.MIX.repeat_interleave(40,0); n=len(mix)
o=R.WX.start; R.WX.start=lambda s:s.set(mix)
def run(reset): Z=F.live(sys.argv[2],p,[{'X':n}],torch.Generator().manual_seed(4),reset=reset); return Z[9][0][24:].mean(0),Z[4][0][24:]
a,act=run(False); b,_=run(True); g=lambda m:f"{float(a[m].mean()):.2f}/{float(b[m].mean()):.2f}"; M=mix; plain=(M[:,1]==0)&(M[:,2]==0)&(M[:,3]==0)
print(sys.argv[1],'plainest look off',g(plain&(M[:,0]==0)),'on',g(plain&(M[:,0]==1)),'| only flip',g((M[:,1]==1)&(M[:,2]==0)&(M[:,3]==0)),'| only hand',g((M[:,1]==0)&(M[:,2]==1)&(M[:,3]==0)),'| only sign',g((M[:,1]==0)&(M[:,2]==0)&(M[:,3]>0)),'| all three',g((M[:,1]==1)&(M[:,2]==1)&(M[:,3]>0)),'| rests',round(float((act==3).float().mean()),2),flush=True)
