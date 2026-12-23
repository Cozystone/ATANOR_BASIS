"""How long do the infants really live while being reared, hungry or not? Beats lived of 64, share reaching the end, and right by age (first / second / third / last quarter of life, among the living).   python lived.py CHECKPOINT HUNGER ROOMS"""
import os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',HUNGRY='ADHP',HUNGER=sys.argv[2])
import torch, flock as F
torch.set_num_threads(4); p={k:v.float()[None] for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; ks=sorted(sys.argv[3]); n=700
Z=F.live('hebb',p,[{k:n for k in ks}],torch.Generator().manual_seed(1),harm=torch.ones(1),act=True)
for j,k in enumerate(ks):
    c=slice(j*n,j*n+n); al,ok=Z[8][0,:,c],Z[9][0,:,c]; q=[float((ok*al)[a:a+16].sum()/al[a:a+16].sum().clamp(min=1)) for a in (0,16,32,48)]; print(f'{sys.argv[1][3:]:28s} hunger x{sys.argv[2]} {k}: beats lived {float(al.sum(0).mean()):.0f} of 64, to the end {float(al[-1].mean()):.2f} | right by age',' '.join(f'{x:.2f}' for x in q),flush=True)
