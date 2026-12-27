"""the push worked out by the engine against the push of torch's own bookkeeping, for the wires that hear one's own words; and that what was lived is what is learnt from"""
import sys,os; sys.path[:0]=['fast10','.']; sys.argv=['x','-']; import torch, anyroom as Y; E,J,D=Y.E,Y.J,Y.DEV; OP=1901858568
th=E.load(['out/snap/fieldnear_yIL892ADGHKNPRJm_4286_u200.pt','out/snap/fieldnear_yIL892ADGHKNPRJm_4285_u200.pt']); a0,b0,z0=E.OFF['back.weight']; print('back wires before',th[:,a0:b0].abs().max().item()); torch.manual_seed(1); th[:,a0:b0].view(2,*z0)[:,:,:14]+=torch.randn(2,z0[0],14,device=D)*.03
with torch.no_grad(): _,Z=Y.lives(E.named(th),[('+',16),('G',16)],OP,5,act=True,floors=(0.,.2),harm=1.,rec=True,T=40)
X,a,LP,V,R,mk,_,hand,DT,FE=Z; print('record',tuple(X.shape),'echo: mean size of foresight, sureness, recall',X[...,51].abs().mean().item(),X[...,52].mean().item(),X[...,53:].abs().mean().item(),'real feeling x10',X[...,50].abs().mean().item())
opts=torch.full((2,),OP,dtype=torch.int32,device=D); adv=torch.randn_like(R); ret=torch.randn_like(R); last=torch.zeros(*a.shape,E.XL,device=D); last[:,1:]=X[:,:-1,:,:24]*0; EL,EW=E.gone(DT,opts); g=E.push(th,X,a,LP,adv,ret,FE,mk,hand,last,EL,EW,opts)
t2=th.clone().requires_grad_(); p=E.named(t2); M,T,n=a.shape; st=J.fresh(M,n,opts=OP); lps,vs,fs=[],[],[]
orig=J.echo_of; q={}; J.echo_of=lambda st,felt:q['e']
for t in range(T):
    x=X[:,t]; q['e']=x[...,51:]; lg,v,fo,st=J.beat(p,x[...,:24].reshape(M,n,3,8),x[...,32],x[...,33],x[...,24:32],x[...,34:51],st,OP); lps.append(lg.log_softmax(2).gather(2,a[:,t].long()[...,None])[...,0]); vs.append(v); fs.append(fo.gather(2,a[:,t].long()[...,None])[...,0])
lp,v,f=torch.stack(lps,1),torch.stack(vs,1),torch.stack(fs,1); print('chance of what was done, lived against learnt from: largest gap',(lp-LP).abs().max().item(),'worth',(v-V).abs().max().item()); m=(mk&1).float()
B=lambda k:(lambda o:slice(o[0],o[1]))(E.OFF[k]); c=lambda x,y:torch.nn.functional.cosine_similarity(x.flatten(),y.flatten(),0).item()
parts=[]
for L in ((-(lp-LP).exp()*adv*m).sum()/1,((v-ret)**2*m).sum(),((f-10*FE)**2*m).sum()): parts.append(torch.autograd.grad(L,t2,retain_graph=True)[0]/m.sum((1,2))[:,None])
A_=torch.stack([x[0] for x in parts],1); w=torch.tensor([[1.],[.5],[1.]],device=D)
for key in ('back.weight','bank.look','act.2.weight','cell.weight_ih_l0','pre.weight','val.weight'): s=B(key); print(key,'agreement %.6f'%c((A_@w)[s,0],g[0][s]),'size',g[0][s].norm().item())
