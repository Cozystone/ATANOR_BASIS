"""V, reared form: how many are still alive at each time, and how many far pairs each life meets."""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F
torch.set_num_threads(6); f=sys.argv[1]; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True).items() if k!='eye'}
Z=F.live('hebb',p,[{'V':1500}],torch.Generator().manual_seed(1),harm=torch.ones(1),act=True); al,ok=Z[8][0],Z[9][0]
print(f,'alive at beat',{t:round(float(al[t].mean()),2) for t in (4,8,16,24,32,40,48,56,63)},'right when alive 0-47',round(float((ok*al)[:48].sum()/al[:48].sum()),2),'from 49',round(float((ok*al)[49:].sum()/al[49:].sum()),2))
