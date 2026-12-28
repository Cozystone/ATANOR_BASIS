import sys,numpy as np,homes,longbrain as L,manyread as M
B,D,W=M.load('practice',200); Y=M.target(B); P={}; nm=sys.argv[1]; m=homes.build(); import torch; m.load_state_dict(torch.load(L.O+f'long_{nm}.pt',weights_only=True)); print('lean',m.lean.tolist(),'sure',torch.nn.functional.softplus(m.sure).item(),'fade',m.fade.sigmoid().item(),'wt',m.wt.tolist())
for o in sys.argv[2:]:
    k=dict(zip(('PLACES','LAG','EDGE','SLOW'),map(float,o.split(',')))); k['PLACES'],k['LAG']=int(k['PLACES']),int(k['LAG']); P[o],Z=homes.says(nm,B,D,tell=True,**k)
    new=(Z>=k['PLACES']); w=W[:,1:]; print(o,'places opened in a life %.1f, bodies met %.1f'%(new.sum(1).mean(),np.mean([len(set(x)) for x in W])),flush=True)
M.table(P,Y,W)
