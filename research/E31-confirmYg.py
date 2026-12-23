import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, sflock as F
torch.set_num_threads(3); s=sys.argv[1]; p={k:v.float()[None] for k,v in torch.load(f'out/keep/infagain-gru_Y_{s}.pt',weights_only=True).items() if k!='eye'}
for seed in (4,77):
    e=F.exam('gru',p,'Y',n=700,seed=seed)[0]; print('plain infant',s,'exam sheet',seed,'worst pace',e['hidden_fed']['Y'],'wiped',e['hidden_fed_wiped']['Y'],e['paces'],flush=True)
