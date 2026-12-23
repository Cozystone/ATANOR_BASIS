"""One infant in every room, on an exam sheet it never saw.   python confirm8.py CHECKPOINT SHEET"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'; os.environ['BARS']='A.61'
import torch, flock as F
torch.set_num_threads(5); f,q=sys.argv[1],int(sys.argv[2]); p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True,map_location='cpu').items() if k!='eye'}
e=F.exam('hebb',p,'ADHKNPRV',n=1200,seed=q)[0]; print(f,'sheet',q,' '.join(f"{k} {e['hidden_fed'][k]:.2f}({F.gap(e,k):+.2f}{'*' if F.gap(e,k)>=.15 else ''})" for k in 'ADHKNPRV'),flush=True)
