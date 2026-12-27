"""Does the child know which of its movements does something, against doing nothing?  python armread.py SEED CHILD...   (armprice_SEED.pkl; at look 240 of a life never lived)
The child of the dots: how far its two foreseen pictures stand apart, this movement against nothing.  The child of the old lessons has no pictures: the length between its two foreseen changes, and the angle between them; both are shown, the better one counts for it."""
import sys,pickle,numpy as np,torch; from cere import Cere; from retina import Retina,Where
O='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.25); X=pickle.load(open(O+f'armprice_{sys.argv[1]}.pkl','rb')); n=len(X); last=np.stack([x[4][4] for x in X]); ok=(last.max(1)>=6)&(last.max(1)>last.min(1)); KEEP={}
def tell(k,P):
    P=np.asarray(P,float); g=last[np.arange(n),P.argmax(1)]/np.maximum(last.mean(1),1e-9); pr=np.array([np.mean([.5 if P[i,a]==P[i,b] else (P[i,a]>P[i,b])==(last[i,a]>last[i,b]) for a in range(5) for b in range(a) if last[i,a]!=last[i,b]] or [np.nan]) for i in range(n)]); se=lambda v:np.nanstd(v[ok])/ok.sum()**.5; KEEP[k]=pr; print(f'{k:44s} effect of its choice {g[ok].mean():.2f}+-{se(g):.2f} | of two, which does more {np.nanmean(pr[ok]):.3f}+-{se(pr):.3f}',flush=True)
T=[[],[]]
for e,_,d,f5,F,_n in X:
    z=e.astype(np.float32).reshape(240,32,2,32,2,3).mean((2,4)).reshape(240,-1); dd=d[1:]; mu=np.abs(z[1:]-z[:-1]).mean(1); far=((z[:-1]-z[-1])**2).sum(1); W=np.exp(-(far-far.min())/(np.median(far)+1e-6)/.3)+1e-6
    for t,w in zip(T,(np.ones(239),W)): t.append([(w*mu)[dd==i].sum()/w[dd==i].sum() if (dd==i).any() else 0 for i in range(5)])
tell('plain tally',T[0]); tell('tally by likeness',T[1]); tell('forked four times before',np.stack([x[4][:4].mean(0) for x in X]))
for ch in sys.argv[2:]:
    sd=torch.load(O+ch+'.pt',weights_only=True); WH='bend.weight' in sd; R='brush.weight' in sd or WH; m=(Where if WH else Retina if R else Cere)().cuda(); m.load_state_dict(sd); m.eval(); A,B=[],[]
    with torch.no_grad():
        for b in range(0,n,32):
            o=X[b:b+32]; N=len(o); t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,a=t(0).transpose(0,1),t(1).transpose(0,1); f5=t(3).long(); d=f5[torch.arange(N)[:,None],t(2).long()].transpose(0,1)
            with torch.autocast('cuda',torch.bfloat16):
                v,w=[torch.cat(z) for z in zip(*[m.sense(e[k:k+10],a[k:k+10],e[k-1] if k else None) for k in range(0,240,10)])]; h,_=m.live(v,w,m.fresh(N,'cuda'),did=d); tr=m.lay(m.start(N,'cuda'),h,v,d); y=h[-1]
                if R: A.append(m.effect(y,f5,tr,*((e[-1],e[-2]) if WH else ())).cpu()); continue
                z=[m.about(y,q,tr).float() for q in [*f5.T,torch.full_like(f5[:,0],18)]]
            raw=[m.alter(q[...,:m.H]).float() for q in z]; c=[m.coming(q) for q in z]; A.append(torch.stack([(q-raw[5]).norm(dim=1) for q in raw[:5]],1).cpu()); B.append(torch.stack([(q-c[5]).norm(dim=1) for q in c[:5]],1).cpu())
    tell(f'{ch}: against nothing'+(', in dots' if R else ', length'),torch.cat(A).numpy()); B and tell(f'{ch}: against nothing, angle',torch.cat(B).numpy())
pickle.dump((ok,KEEP),open(O+f'armread_{sys.argv[1]}.pkl','wb'))
