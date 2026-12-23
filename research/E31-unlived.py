"""Infants that lived in one room only, examined in all the others.   python unlived.py CHECKPOINT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'; os.environ['BARS']='A.61'
import torch, flock as F
torch.set_num_threads(5); f=sys.argv[1]
p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True,map_location='cpu').items() if k!='eye'} if f!='newborn' else {k:v.float()[None].cpu() for k,v in F.make('hebb',5).state_dict().items() if k!='eye'}
e=F.exam('hebb',p,'ADGHKNPR',n=1000,seed=4)[0]; print(f"{f:9s}",' '.join(f"{k} {e['hidden_fed'][k]:.2f}/{e['hidden_fed_wiped'][k]:.2f}" for k in 'ADGHKNPR'),flush=True)
