"""Does the child know which of its movements does something, against doing nothing?  The lives and the truth of matter.py, read by a child: at look 240 it foresees the change each of its five movements would bring.
Its liking: how far that foreseen change stands from the middle of the five (its own effect, in size); beside it the bare size, and the old liking (directions only).
python matters.py SEED LIVES CHILD..."""
import sys,numpy as np,multiprocessing as mp,os
def full(x): from matter import one; return one(x,True)
if __name__=='__main__':
    seed,n=int(sys.argv[1]),int(sys.argv[2])
    with mp.Pool(6) as p: X=p.map(full,[(seed*100000+i,i) for i in range(n)],chunksize=2)
    import torch; from cere import Cere; from change import ChRecalling; O='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.2); last=np.stack([x[4][4] for x in X]); before=np.stack([x[4][:4].mean(0) for x in X]); nm=np.array([x[5] for x in X]); ws=sorted(set(nm)); ok=(last.max(1)>=6)&(last.max(1)>last.min(1)); print(ok.sum(),'moments,',len(set(nm[ok])),'worlds',flush=True)
    much=[]
    for e,a,d,f5,F,_ in X:
        z=e.astype(np.float32).reshape(240,32,2,32,2,3).mean((2,4)).reshape(240,-1); dd=d[1:]; mu=np.abs(z[1:]-z[:-1]).mean(1); far=((z[:-1]-z[-1])**2).sum(1); W=np.exp(-(far-far.min())/(np.median(far)+1e-6)/.3)+1e-6; much.append([(W[dd==i]*mu[dd==i]).sum()/W[dd==i].sum() if (dd==i).any() else 0 for i in range(5)])
    def tell(k,P,base=None):
        P=np.asarray(P,float); P=P+np.random.default_rng(0).random(P.shape)*1e-9; best=P.argmax(1); gain=last[np.arange(n),best]/np.maximum(last.mean(1),1e-9); pr=np.array([np.mean([(P[i,a]>P[i,b])==(last[i,a]>last[i,b]) for a in range(5) for b in range(a) if last[i,a]!=last[i,b]] or [np.nan]) for i in range(n)]); o=[]
        for v in (gain,pr): m=np.array([np.nanmean(v[(nm==w)&ok]) for w in ws if ((nm==w)&ok).any()]); o+=[m.mean(),m.std(ddof=1)/len(m)**.5]
        print(f'{k:44s} effect of its choice {o[0]:.2f}+-{o[1]:.2f} (by lot 1.00) | of two, which does more {o[2]:.3f}+-{o[3]:.3f} (.50)',flush=True)
    tell('forked at four moments before (ceiling)',before); tell('tally of how much moved, by likeness',much)
    for ch in sys.argv[3:]:
        sd=torch.load(O+ch+'.pt',weights_only=True); m=(Cere if 'trust' in sd else ChRecalling)().cuda(); m.load_state_dict(sd); m.eval(); own,size,old=[],[],[]
        with torch.no_grad():
            for b in range(0,n,32):
                o=X[b:b+32]; N=len(o); t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,a=t(0).transpose(0,1),t(1).transpose(0,1); f5=t(3).long(); d=f5[torch.arange(N)[:,None],t(2).long()].transpose(0,1)
                with torch.autocast('cuda',torch.bfloat16):
                    v,w=[torch.cat(z) for z in zip(*[m.sense(e[k:k+10],a[k:k+10],e[k-1] if k else None) for k in range(0,240,10)])]; h,_=m.live(v,w,m.fresh(N,'cuda'),did=d); tr=m.lay(m.start(N,'cuda'),h,v,d); z=torch.stack([m.about(h[-1],f5[:,j],tr).float() for j in range(5)],1)
                raw=m.alter(z[...,:m.H].float()).float(); q=m.coming(z); own.append((raw-raw.median(1,keepdim=True)[0]).norm(dim=2)); size.append(raw.norm(dim=2)); old.append((q-(q.sum(1,keepdim=True)-q)/4).norm(dim=2))
        for k,P in (('own effect, in size',own),('bare size of the change',size),('the old liking',old)): tell(f'{ch}: {k}',torch.cat(P).cpu().numpy())
