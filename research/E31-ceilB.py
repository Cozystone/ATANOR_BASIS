import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I
for who in ('rest always','right thing always','any thing always','answer'):
    g=torch.Generator().manual_seed(3); n=4000; w=I.WB(n,g,True); hit=tot=0; st=0
    for t in range(I.L):
        w.sense(); a=dict(zip(('rest always','right thing always','any thing always','answer'),(torch.full((n,),3),w.v.argmax(1),torch.randint(0,3,(n,)),w.best)))[who]; _,_,ok,p,_=w.step(a); hit+=int((ok&p).sum()); tot+=int(p.sum()); st+=float(w.store.mean())/I.L
    print(who,'right',round(hit/max(tot,1),2),'alive',round(float(w.alive.float().mean()),2),'store',round(st,2))
