import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F
torch.set_num_threads(6); p0={k:v.float()[None] for k,v in torch.load('out/infwide-hebb_ADGHKNPR_1.pt',weights_only=True).items() if k!='eye'}; r=[]
Z=F.live('hebb',p0,[{'G':64,'K':64}],torch.Generator().manual_seed(1),harm=torch.ones(1),act=True)
for m in (1,4): F.MICRO=m; p=dict(p0); o=F.Adam(p); F.learn('hebb',p,o,Z,torch.Generator().manual_seed(2),epochs=1); r.append(p)
print('largest difference one piece vs four', max(float((r[0][k]-r[1][k]).abs().max()) for k in p0),'moved',max(float((r[0][k]-p0[k]).abs().max()) for k in p0))
