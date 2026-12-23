"""Which way does each room pull the weights? One learning push per room (as in rearing: act by chance, full harm, joint scaling of advantages), its size and its angle to G's push. G split in two halves gives the angle that chance alone leaves.   python pull.py CKPT NET SEED"""
import os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',HUNGRY='D',HUNGER='2')
import torch, flock as F
from infant2 import L
torch.set_num_threads(3); f,net,sd=sys.argv[1],sys.argv[2],int(sys.argv[3]); KS='ADGHKNPR'; n=700
p={k:v.float()[None] for k,v in (torch.load(f'out/{f}.pt',weights_only=True) if f!='newborn' else F.make(net,5).state_dict()).items() if k!='eye'}
Z=F.live(net,p,[{k:n for k in KS}],torch.Generator().manual_seed(sd),harm=torch.ones(1),act=True); look,rest,felt,sound,a,lp0,V,R,M,_,_=Z; N=a.shape[2]; adv=torch.zeros_like(R); last=nv=torch.zeros(1,N)
for t in reversed(range(L)):
    on=M[:,t+1] if t+1<L else torch.zeros(1,N); d=R[:,t]*10+.95*nv*on-V[:,t]; last=d+.95*.95*last*on; adv[:,t]=last; nv=V[:,t]
ret=adv+V; mu=(adv*M).sum()/M.sum(); sdv=(((adv-mu)**2*M).sum()/M.sum()).sqrt(); adv=(adv-mu)/sdv
def push(q,part):
    pr={k:v.clone().requires_grad_() for k,v in p.items()}; m=M[:,:,q]; f_=lambda x:(x*m).sum()/M.sum()*N/len(q)      # weight a room has if every room had the same number of lives
    _,lg,v,fo=F.fwd(net,pr,look[:,:,q],rest[:,:,q],felt[:,:,q],sound[:,:,q],torch.zeros(1,len(q),F.HID[net])); lp=lg.log_softmax(3).gather(3,a[:,:,q,None])[...,0]
    l=-f_(lp*adv[:,:,q]) if part=='act' else .5*f_((v-ret[:,:,q])**2)+f_((fo.gather(3,a[:,:,q,None])[...,0]-R[:,:,q]*10)**2); g=torch.autograd.grad(l,list(pr.values()),allow_unused=True); return torch.cat([torch.zeros_like(x).flatten() if y is None else y.flatten() for x,y in zip(pr.values(),g)])
cos=lambda x,y:float(x@y/(x.norm()*y.norm()+1e-12))
for part in ('act','know'):
    P={k:push(torch.arange(j*n,j*n+n),part) for j,k in enumerate(KS)}; j=KS.index('G')*n; h=[push(torch.arange(j+c*n//2,j+(c+1)*n//2),part) for c in (0,1)]; al=sum(P.values()); ot=al-P['G']
    print(f"{f} {part}: size",' '.join(f"{k} {float(P[k].norm()):.3f}" for k in KS),'| angle to G',' '.join(f"{k} {cos(P[k],P['G']):+.2f}" for k in KS if k!='G'),f"| G half to half {cos(*h):+.2f}, G to all others {cos(P['G'],ot):+.2f}, G to the whole {cos(P['G'],al):+.2f}",flush=True)
j=KS.index('G')*n; print('advantage spread by room',{k:round(float(((adv[:,:,i*n:i*n+n]**2*M[:,:,i*n:i*n+n]).sum()/M[:,:,i*n:i*n+n].sum()).sqrt()),2) for i,k in enumerate(KS)},'beats lived',{k:round(float(M[:,:,i*n:i*n+n].sum()/n),0) for i,k in enumerate(KS)},flush=True)
