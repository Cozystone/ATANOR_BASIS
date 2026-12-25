"""does the push of fast10 agree with autograd through its own plain brain, echo and all; and is an old brain unchanged with the ear at zero"""
import sys; sys.path[:0]=['fast10','.']; sys.argv=['x','-']
import torch, anyroom as Y; E,J=Y.E,Y.J; DEV=Y.DEV; OP=1901858568; EC=OP|33554432
th=E.load([f'out/snap/law4_2_{s}_u1000.pt' for s in (4283,4284)]); p=E.named(th)
with torch.no_grad(): a=Y.lives(p,[('2',400)],OP,3,True)['2'][0]; b=Y.lives(p,[('2',400)],EC,3,True)['2'][0]; print('old',a.tolist(),'ear at zero',b.tolist())
g=torch.Generator(device=DEV).manual_seed(1); p['bank.echo'][:]=1.2*torch.randn(p['bank.echo'].shape,generator=g,device=DEV); p['bank.sixth'][:]=torch.randn(p['bank.sixth'].shape,generator=g,device=DEV)
for T_ in (64,):
    with torch.no_grad(): _,Z=Y.lives(p,[('2',24)],EC,7,act=True,rec=True)
    X,ac,LP,V,R,mk,_,hand,DT,FE=Z; M,T,n=ac.shape; m=(mk&1).float(); adv=torch.randn(M,T,n,generator=g,device=DEV); ret=V+.3*torch.randn(M,T,n,generator=g,device=DEV); lp0=LP+.1*torch.randn(M,T,n,generator=g,device=DEV); opts=torch.full((M,),EC,dtype=torch.int32,device=DEV); EL,EW=E.gone(DT,opts); last=torch.zeros(M,T,n,24,device=DEV); last[:,1:]=X[:,:-1,:,:24]; last*=((opts&2)>0).view(M,1,1,1)
    mine=E.named(E.push(th,X,ac,lp0,adv,ret,FE,mk,hand,last,EL,EW,opts))
    P={k:v.clone().requires_grad_(True) for k,v in p.items()}; st=J.fresh(M,n,opts=EC); loss=0.; c=m.sum((1,2))
    for t in range(T):
        x=X[:,t].float(); lg,v,fo,st=J.beat(P,x[...,:24].view(M,n,3,8),x[...,32],x[...,33],x[...,24:32],x[...,34:51],st,EC); lp=lg.log_softmax(2); l=lp.gather(2,ac[:,t].long()[...,None])[...,0]; ra=(l-lp0[:,t]).exp(); loss=loss+((-torch.minimum(ra*adv[:,t],ra.clamp(.8,1.2)*adv[:,t])+.5*(v-ret[:,t])**2+E.F.ENT*(lp.exp()*lp).sum(2)+(fo.gather(2,ac[:,t].long()[...,None])[...,0]-FE[:,t]*10)**2)*m[:,t]).sum(1)/c
    G=torch.autograd.grad(loss.sum(),list(P.values()),allow_unused=True)
    for (k,_),z in zip(P.items(),G):
        if z is None: z=torch.zeros_like(mine[k])
        if z.norm()>0 or mine[k].norm()>0: d=((z-mine[k]).norm()/(z.norm()+1e-9)).item(); print('%-18s %.4f %.2e'%(k,d,z.norm().item())) if d>.02 or 'bank' in k else None
