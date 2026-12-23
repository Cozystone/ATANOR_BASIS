"""Can being right in a room come back to teach what to keep in an earlier one? Size of the push on the keeping wires (gate) that comes from the THIRD room's right acts, when learning looks back over one room and over three."""
import torch, flock as F, onspan as O
p0=torch.load('out/keep/onward_on101.pt',weights_only=True,map_location=F.DEV); p={k:v.float()[None] for k,v in p0.items() if k!='eye'}; n=256; g=torch.Generator(device=F.DEV).manual_seed(1); h=torch.zeros(1,n,O.H,device=F.DEV); f=torch.zeros(n,F.D+2*F.A+1,device=F.DEV); Zs=[]; hs=[]; R=None
for d in range(3): hs.append(h); Z,h,f,_,_=O.stretch(p,h,f,g,again=R if d==2 else None); Zs.append(Z); R=O.stretch.room if d==0 else R
for name,start in (('looks back over one room',2),('looks back over three rooms',0)):
    q={k:v.clone().requires_grad_() for k,v in p.items()}; Z=[torch.cat(z,1) for z in zip(*Zs[start:])]; look,rest,felt,sound,a=Z[:5]; h0=hs[start].clone().requires_grad_(); T0=64*(2-start)
    e=[torch.zeros(1,look.shape[1],n,1,device=F.DEV,requires_grad=True)]; lg=F.fwd('corr',q,look,rest,felt,sound,h0)[1]; v=lg.log_softmax(3).gather(3,a[...,None])[:,T0:,:,0].mean(); G=torch.autograd.grad(v,[q['gate.weight'],look.requires_grad_() if False else h0],allow_unused=True)
    print(name,'| push on the keeping wires',f'{float(G[0].norm()):.2e}','| the memory it entered with matters',f'{float(G[1].norm()):.2e}')
