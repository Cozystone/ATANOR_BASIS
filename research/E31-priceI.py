"""Room i, hand-made habits, exam make: right (t>=24) by which sign means something.  plain: each thing's last worth. lamp: always turned by the lamp. apart: each thing kept apart for all eight faces of the signs, else its last worth. solver: four readings kept side by side, trust the one that has told worths best."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, roomsX as R
def run(way,n=3000):
    w=R.Wi(n,torch.Generator().manual_seed(3),True); i=torch.arange(n); m=torch.zeros(n,4,4); c=torch.zeros(n,4,8); tr=torch.zeros(n,4); hit=[]
    for t in range(64):
        w.sense(); q=torch.einsum('nkd,nqd->nkq',w.look,w.base).argmax(2); blank=w.look.abs().sum(2)<1e-6; f=w.face; ctx=f[:,0]+2*f[:,1]+4*f[:,2]; sg=torch.cat([torch.ones(n,1),1.-2*f.float()],1); r=m[i[:,None],q]*sg[:,None]      # n k 4: what each reading says now
        if way=='plain': est=r[:,:,0]
        elif way=='lamp': est=r[:,:,1]
        elif way=='apart': x=c[i[:,None],q,ctx[:,None].expand(n,3)]; est=torch.where(x!=0,x*2,r[:,:,0])
        elif way=='turns': est=(r*(tr[:,None]==tr.max(1).values[:,None,None])).sum(2)
        else: est=(r*(2.*tr).softmax(1)[:,None]).sum(2)
        a=(est.masked_fill(blank,-9.)+1e-4*torch.rand(n,3)).argmax(1); hit.append((a==w.best).float()) if t>=24 else None
        v=torch.sign(w.v[i,a]); nb=~blank[i,a]; qa=q[i,a]; tr[nb]+=(r[i,a]*v[:,None])[nb]; m[i[nb],qa[nb]]=(v[:,None]*sg)[nb]; c[i[nb],qa[nb],ctx[nb]]=v[nb]; w.step(a)
    h=torch.stack(hit).mean(0); return [round(float(h.mean()),3)]+[round(float(h[w.mix[:,3]==k].mean()),2) for k in range(4)]
for k in ('plain','lamp','apart','turns','solver'): print(k,run(k),flush=True)
