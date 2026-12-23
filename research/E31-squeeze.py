"""How much does the bounded shared strength press together two acts the being is choosing between?   python squeeze.py CKPT NET ROOM"""
import os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61',FIRM='4.3')
import torch, flock as F
torch.set_num_threads(3); net=sys.argv[2]; p={k:v.float()[None] for k,v in torch.load(f'out/{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}; n=600
Z=F.live(net,p,[{sys.argv[3]:n}],torch.Generator().manual_seed(7),harm=torch.ones(1),act=True); look,rest,felt,sound,a,lp0,V,R,M=Z[:9]
F.FIRM=0.; raw=F.fwd(net,p,look,rest,felt,sound,torch.zeros(1,n,F.HID[net]))[1][0]; m=M[0]>0; l=raw-raw.mean(-1,keepdim=True); s=l.norm(dim=-1); k=1/(1+(s/4.3)**2).sqrt(); t=l.topk(2,-1).values; g=t[...,0]-t[...,1]
print(sys.argv[1],sys.argv[3],'| length of the wish before the bound',round(float(s[m].median()),1),'| kept share',round(float(k[m].median()),2),'| gap of best two before',round(float(g[m].median()),3),'after',round(float((g*k)[m].median()),3),flush=True)
