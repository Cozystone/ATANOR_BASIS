"""What could a perfect memory of the room be worth in the first 12 beats back? The infant re-enters at once with the memory it had at the end of that room put back whole after GAP rooms (no overwriting)."""
import torch, onhome as O, infant2 as I
from flock import DEV, D, A
p=[torch.load(f'out/keep/onward_on{s}.pt',weights_only=True,map_location=DEV) for s in (101,102)]; p={k:torch.stack([q[k] for q in p]).float() for k in p[0]}; n=2048; g=torch.Generator(device=DEV).manual_seed(5); I.Base.floor=.2; h=torch.zeros(2,n,O.H,device=DEV); felt=torch.zeros(2*n,D+2*A+1,device=DEV); f=lambda Z,k: [round(float(x),3) for x in Z[9][:,k].mean((1,2))]
_,h,felt,_,_=O.stretch(p,h,felt,g,True,False,False); Z,h,felt,_,kd=O.stretch(p,h,felt,g,True,False,False); R=O.stretch.room; keep=h.clone(); Z2=O.stretch(p,keep,felt,g,True,False,False,again=R)[0]; Z3=O.stretch(p,keep,felt,g,True,False,False)[0]
s=slice(0,12); print('first time',f(Z,s),'late in the room',f(Z,slice(32,64)),'| back with the memory whole',f(Z2,s),'new room',f(Z3,s))
b=lambda Z:[round(float(((Z[9][:,:12].mean(1)).flatten()*(kd==j)).sum()/(kd==j).sum()),2) for j in range(8)]; print('kinds',O.KS,'back whole',b(Z2),'new',b(Z3))
