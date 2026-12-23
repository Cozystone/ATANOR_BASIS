"""Open-mind sweep: put infants into rooms they never lived in and see whether something opened by itself. fed exam, right / right with the memory wiped / width over max(wiped, floor).   python sweep.py CHECKPOINT NET SHEET"""
import os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61')
import torch, flock as F
torch.set_num_threads(3); f,net,sheet=sys.argv[1],sys.argv[2],int(sys.argv[3]); KS='ADGHJKNPR'
p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True,map_location='cpu').items() if k!='eye'} if f!='newborn' else {k:v[None] for k,v in F.make(net,5).state_dict().items() if k!='eye'}
e=F.exam(net,p,KS,n=1000,seed=sheet)[0]; print(f"{f:26s}",' '.join(f"{k} {e['hidden_fed'][k]:.2f}/{e['hidden_fed_wiped'][k]:.2f}{'*' if F.gap(e,k)>=.15 else ' '}" for k in KS),flush=True)
