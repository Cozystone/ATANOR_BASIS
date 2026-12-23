import os; os.environ.update(CUDA_VISIBLE_DEVICES='-1',HUNGRY='AD',HUNGER='2')
import torch, flock as F, json
torch.set_num_threads(6); p={k:v.float()[None] for k,v in torch.load('out/B1.pt',weights_only=True).items() if k!='eye'}
for h in (None,torch.ones(1)):
    Z=F.live('hebb',p,[{'A':400,'D':400,'K':400}],torch.Generator().manual_seed(1),harm=h); r=Z[1][0]; print('training' if h is not None else 'exam    ','store at the end, alive: ',[(round(float(r[-1,i:i+400,0].mean()),2),round(float(Z[8][0,-1,i:i+400].mean()),2)) for i in (0,400,800)])
print('baseline, last three exams of the bundle infants'); 
for s in (1,2,3): H=json.load(open(f'out/infbundle-hebb_ADGHKNPR_{s}.json'))[-3:]; print(s,{k:round(sum(e['hidden_fed'][k] for e in H)/3,3) for k in 'ADGHKNPR'})
