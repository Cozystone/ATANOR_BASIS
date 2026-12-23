"""Infants that passed A alone, on exam sheets they never saw.   python confirmA.py NET SEED [TAG]"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(3); net,s=sys.argv[1:3]; p={k:v.float()[None] for k,v in torch.load(f'out/infturn-{net}_A_{s}.pt',weights_only=True,map_location='cpu').items() if k!='eye'}
for q in (4,77):
    r=[]
    for wipe in (False,True):
        I.Base.floor=.2; Z=F.live(net,p,[{'A':3000}],torch.Generator().manual_seed(q),True,reset=wipe); I.Base.floor=0.; pr=Z[10][0]>0; r.append(float(Z[9][0][pr].mean()))
    print(net,s,'sheet',q,f'{r[0]:.3f} wiped {r[1]:.3f} gap {r[0]-max(r[1],.61):.3f}',flush=True)
