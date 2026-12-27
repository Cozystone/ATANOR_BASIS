"""Audit (12-28), asked for by the founder: how much better than no mind at all is the hand sense, and how sure is it?  Same moments for all; doubt counted over the 16 worlds, not over moments.  python audit.py SEED"""
import sys,re,pickle,torch,numpy as np,inspect,lived; from cere import Cere; D='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.2); X=pickle.load(open(D+f'fresh_{sys.argv[1]}.pkl','rb')); W=np.array([x[-1] for x in X]); ws=sorted(set(W))
s=inspect.getsource(lived.on).replace('return float(torch.cat(ok).mean())','return torch.cat(ok).cpu().numpy()'); ns=dict(vars(lived)); exec(s,ns); on=ns['on']; R={}
def habit(blur,last=240):
    ok=[]
    for E,A,Dd,x,y,fx,fy,_ in X:
        E=torch.from_numpy(np.concatenate([E[-last:],fx[None],fy[None]])).float().permute(0,3,1,2); E=torch.nn.functional.avg_pool2d(E,blur) if blur>1 else E; d=torch.from_numpy(np.asarray(Dd[-last:])); ch=E[1:last]-E[:last-1]; m=[ch[d[1:]==k].mean(0) if (d[1:]==k).any() else torch.zeros_like(ch[0]) for k in (x,y)]; a,b=E[last]-E[last-1],E[last+1]-E[last-1]; q=((m[0]-m[1])*(a-b)).sum().item(); ok.append(.5 if q==0 else float(q>0))
    return np.array(ok)
for b in (1,2,4): R[f'no mind, mean change, blur {b}']=habit(b)
for n in ('k4','k2','k6','k7'):
    m=Cere().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True)); R[n]=on(m,X,240)
g=np.random.default_rng(0); idx={w:np.where(W==w)[0] for w in ws}
def boot(v): return np.std([v[np.concatenate([idx[ws[i]] for i in g.integers(0,len(ws),len(ws))])].mean() for _ in range(2000)])
best=max((k for k in R if k[:2]=='no'),key=lambda k:R[k].mean()); print(len(X),'moments in',len(ws),'worlds')
for k,v in R.items(): print(f'{k:32s} {v.mean():.3f} +-{boot(v):.3f} | less the best without a mind {(v-R[best]).mean():+.3f} +-{boot(v-R[best]):.3f} | worlds where it is above: {sum((v-R[best])[idx[w]].mean()>0 for w in ws)} of {len(ws)}')
c=np.mean([R[k] for k in ('k4','k2','k6','k7')],0); print({w:(round(c[idx[w]].mean(),2),round(R[best][idx[w]].mean(),2),len(idx[w])) for w in ws})
