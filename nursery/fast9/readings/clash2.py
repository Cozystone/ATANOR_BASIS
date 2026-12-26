"""do the kinds of life push against each other?  one push a kind, two halves of other lives (the halves give the ceiling).  python tmp/clash.py REPEATS FILE.."""
import sys; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, engine as E, plain_5 as J
OP=1901858568; F=ARG[1:]; M=len(F); th=E.load(F); th=E.lean(th,0.*torch.zeros(M,device=E.DEV)); op=torch.full((M,),OP,dtype=torch.int32,device=E.DEV); L=E.L
PART='all'
ORD='yIL892ADGHKNPRJm'
@torch.no_grad()
def grad(plan,T,gam,seed):
    _,Z=Y.lives(E.named(th),plan,OP,seed,act=True,floors=(0.,.2),rec=True,T=T); X,a,LP,V,R,mk,_,hand,DT,FE=Z; n=a.shape[2]; last=torch.zeros(M,T,n,E.XL,device=E.DEV); last[:,1:]=X[:,:-1,:,:24]; last*=((op&E.AFTER)>0).view(M,1,1,1)
    EL,EW=E.gone(DT,op); adv=E.gae(R,V,mk,gam,.95,DT); m=(mk&1).float(); s2=lambda x:x.sum((1,2),keepdim=True); ret=adv+V; mu=s2(adv*m)/s2(m); err=(s2((adv)**2*m)/s2(m)).flatten(); adv=(adv-mu)/((s2((adv-mu)**2*m)/s2(m)).sqrt()+1e-6)
    c=(mk&1).sum((1,2)).float(); g=0
    if PART=='act': ret=V.clone()
    if PART=='worth': adv=adv*0
    if PART=='rest': adv=adv*0; ret=V.clone()
    for h in torch.arange(n,device=E.DEV).chunk(max(1,n*T//32768)): g=g+E.push(th,*[x.index_select(2,h) for x in (X,a,LP,adv,ret,FE,mk,hand,last,EL,EW)],op,cnt=c)
    return g,err
KINDS={'ord':([(k,64) for k in ORD],L,.95),'2':([('2',192)],256,.99),'m':([('m',192)],256,.99),'d':([('d',192)],256,.95)}
KINDS.update({'o:'+k:([(k,384)],L,.95) for k in 'IL9AR'})
cos=lambda a,b:(a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)+1e-12); f=lambda x:' '.join('%6.2f'%v for v in x.tolist()); W={}
for PART in ('act','worth','rest'):
    for k in ('ord','2','m','d','o:I','o:9'):
        pl,T,gm=KINDS[k]; h=[sum(grad(pl,T,gm,81000+r)[0] for r in b)/2 for b in ((1,2),(3,4))]; W[PART,k]=h; print(f'{PART:6}{k:4} size',f((h[0]+h[1]).norm(dim=1)/2),'| itself',f(cos(*h)),flush=True)
for PART in ('act','worth'):
    print(PART,'agreement between kinds')
    for a in ('ord','2','m','d'): print(f'{a:4}',' '.join('%6.2f'%((cos(W[PART,a][0],W[PART,b][1])+cos(W[PART,a][1],W[PART,b][0]))/2).mean() for b in ('ord','2','m','d')))
