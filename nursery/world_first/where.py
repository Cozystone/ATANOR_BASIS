"""After the second design missed: where is it lost, in the eye or behind it?  Seed 41 (already read, diagnosis only).  The same tally of 'how much moved under each movement', but over what the child's own eye gives; and how far its foresight for five movements parts at all.
python where.py CHILD"""
import sys,numpy as np,multiprocessing as mp
from matters import full
if __name__=='__main__':
    n=384
    with mp.Pool(6) as p: X=p.map(full,[(4100000+i,i) for i in range(n)],chunksize=2)
    import torch; from cere import Cere; torch.cuda.set_per_process_memory_fraction(.2); m=Cere().cuda(); m.load_state_dict(torch.load('out/'+sys.argv[1]+'.pt',weights_only=True)); m.eval(); last=np.stack([x[4][4] for x in X]); nm=np.array([x[5] for x in X]); ws=sorted(set(nm)); ok=(last.max(1)>=6)&(last.max(1)>last.min(1)); R={k:[] for k in ('eye, plain','eye, by likeness of its eye','eye, only the part of change its foresight can see (turn)','thought (state), plain')}; part=[]
    with torch.no_grad():
        for b in range(0,n,32):
            o=X[b:b+32]; N=len(o); t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,a=t(0).transpose(0,1),t(1).transpose(0,1); f5=t(3).long(); k=t(2).long(); d=f5[torch.arange(N)[:,None],k].transpose(0,1)
            with torch.autocast('cuda',torch.bfloat16):
                v,w=[torch.cat(z) for z in zip(*[m.sense(e[j:j+10],a[j:j+10],e[j-1] if j else None) for j in range(0,240,10)])]; h,_=m.live(v,w,m.fresh(N,'cuda'),did=d); tr=m.lay(m.start(N,'cuda'),h,v,d); z=torch.stack([m.about(h[-1],f5[:,j],tr).float() for j in range(5)],1)
            raw=m.alter(z[...,:m.H]).float(); part.append(((raw-raw.mean(1,keepdim=True)).norm(dim=2).mean(1)/raw.norm(dim=2).mean(1)).cpu()); v=v.float(); dv=v[1:]-v[:-1]; K=k.T[1:]; one=torch.nn.functional.one_hot(K,5).float(); far=(v[:-1]-v[-1]).square().sum(2); W=torch.exp(-(far-far.min(0)[0])/far.median(0)[0]/.3)+1e-6
            f=lambda much,W:((W*much)[...,None]*one).sum(0)/((W[...,None]*one).sum(0)+1e-9); I=torch.ones_like(W); hh=h.float()
            for key,u in zip(R,(f(dv.norm(dim=2),I),f(dv.norm(dim=2),W),f(m.turn(dv/8).float().norm(dim=2),W),f((hh[1:]-hh[:-1]).norm(dim=2),I))): R[key].append(u.cpu())
    print(sys.argv[1],'how far its foresight for the five movements parts, against its whole length: %.3f'%torch.cat(part).mean())
    for key,P in R.items():
        P=torch.cat(P).numpy(); best=P.argmax(1); g=last[np.arange(n),best]/np.maximum(last.mean(1),1e-9); pr=np.array([np.mean([(P[i,a]>P[i,b])==(last[i,a]>last[i,b]) for a in range(5) for b in range(a) if last[i,a]!=last[i,b]] or [np.nan]) for i in range(n)]); q=lambda v:np.array([np.nanmean(v[(nm==w)&ok]) for w in ws if ((nm==w)&ok).any()]); print(f'   {key:58s} effect {q(g).mean():.2f}+-{q(g).std(ddof=1)/4:.2f} | pairs {q(pr).mean():.3f}+-{q(pr).std(ddof=1)/4:.3f}',flush=True)
