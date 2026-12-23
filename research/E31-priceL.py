"""What is the lamp worth in room l? Hand-made habits, exam make. right (t>=24) of: chance; keep each thing's last worth, no lamp; lamp-on and lamp-off kept apart; worth turned by the lamp (one touch tells both)."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I, roomsX as R
def run(way,n=1500):
    w=R.Wl(n,torch.Generator().manual_seed(3),True); i=torch.arange(n); m=torch.zeros(n,4,2); hit=[]; 
    for t in range(64):
        w.sense(); lit=w.lamp.long(); sim=torch.einsum('nkd,nqd->nkq',w.look,w.base); blank=w.look.abs().sum(2)<1e-6; q=sim.argmax(2)
        side=lit[:,None].expand(n,3); sg=1-2*lit.float()
        est=dict(plain=m[i[:,None],q,0],apart=m[i[:,None],q,side],turned=m[i[:,None],q,0]*sg[:,None],chance=torch.zeros(n,3))[way].masked_fill(blank,-9.); a=(est+1e-4*torch.rand(n,3)).argmax(1); ok=(a==w.best)&w.probe
        if bool(w.probe.any()): hit.append((a==w.best).float())
        v=w.v[i,a]; qa=q[i,a]; nb=~blank[i,a]; col=side[i,a] if way=='apart' else torch.zeros(n,dtype=torch.long); x=torch.sign(v)*(sg if way=='turned' else 1.); m[i[nb],qa[nb],col[nb]]=x[nb]; w.step(a)
    return round(float(torch.stack(hit).mean()),3)
print({k:run(k) for k in ('chance','plain','apart','turned')})
