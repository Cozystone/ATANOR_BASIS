"""Room G alone, on an exam sheet the infant never saw.   python confirmG.py CHECKPOINT SHEET"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F
torch.set_num_threads(4); f,q=sys.argv[1],int(sys.argv[2]); p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True,map_location='cpu').items() if k!='eye'}
e=F.exam('hebb',p,'G',n=3000,seed=q)[0]; print(f,'sheet',q,e['hidden_fed'],'wiped',e['hidden_fed_wiped'],flush=True)
