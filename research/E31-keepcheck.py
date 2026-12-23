"""An infant that already infers, put into the rooms that pay for it: does it live, and does it infer there?   python keepcheck.py CHECKPOINT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F
torch.set_num_threads(5); f=sys.argv[1]; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True).items() if k!='eye'}
for k in 'GVW':
    Z=F.live('hebb',p,[{k:1500}],torch.Generator().manual_seed(6),harm=torch.ones(1),act=True); al,ok,pr=Z[8][0],Z[9][0],Z[10][0]>0; far={'G':44,'V':49,'W':54}[k]
    print(f,k,'alive when the far pairs begin',round(float(al[far].mean()),2),'at the end',round(float(al[-1].mean()),2),'| neighbours right',round(float((ok*al)[:far].sum()/al[:far].sum()),2),'far right',round(float(ok[pr&(al>0)].mean()),2),flush=True)
