"""The hand given to a child of the arm's world (12-28).  Each time a movement ends it pictures, for its five movements and for doing nothing, how the look will change; the more a movement's picture stands apart from nothing's, the likelier it is drawn.  An act that makes something happen is worth more than one that does not (allowed by the founder on 12-07 and 12-16); which acts those are is its own finding.
Given by the designer: that worth, how sharply (own1, own3), 8 looks for every movement of every hand.  Nothing told, no score fed back.
cut: the same worths, but handed to the wrong movements: a hand as uneven, that does not know.
Asked: does a life by its own hand make more happen, to the arm and to the things, and does the brain know its movements better after it than after a restless one?      python ownhand.py SEED LIVES CHILD..."""
import sys,time,numpy as np,multiprocessing as mp
def work(c,seeds,s0):
    from arm import Shapes,Arm,NT; sh=Shapes(s0,4); W=[]
    for s in seeds: w=Arm(sh,int(s)); w.left=10**9; W.append(w)
    c.send(np.stack([w.name5 for w in W])); at=lambda w:w.d.qpos[6:].reshape(NT,7)[:,:3].copy()
    while True:
        a=c.recv()
        if a is None: return
        if isinstance(a,str):
            R=[]
            for w in W:
                st=w.save(); r=[]
                for i in (0,1,2,3,4,None):
                    w.load(st)
                    for _ in range(8): f=w.look(i)[0]
                    r.append(f.astype(np.int16))
                w.load(st); R.append([(np.abs(r[i]-r[5]).max(2)>40).sum() for i in range(5)])
            c.send(np.array(R,float)); continue
        o=[]
        for w,i in zip(W,a): p=at(w); x=w.move(int(i)); o.append((x[0],x[1],(np.linalg.norm(at(w)-p,axis=1)*w.there).sum()))
        c.send((np.stack([x[0] for x in o]),np.stack([x[1] for x in o]),np.array([x[2] for x in o])))
class Worlds:
    def __init__(s,n,seed,procs=6):
        s.cut=np.array_split(np.arange(n),procs); s.c=[]
        for j,k in enumerate(s.cut): a,b=mp.Pipe(); mp.Process(target=work,args=(b,seed*100000+k,seed*1000+j),daemon=True).start(); s.c.append(a)
        s.five=np.concatenate([c.recv() for c in s.c])
    def step(s,a): [c.send(a[k]) for c,k in zip(s.c,s.cut)]; o=[c.recv() for c in s.c]; return [np.concatenate([x[i] for x in o]) for i in range(3)]
    def exam(s): [c.send('exam') for c in s.c]; return np.concatenate([c.recv() for c in s.c])
    def end(s): [c.send(None) for c in s.c]
def main():
    import torch; from cere import Cere; from retina import Where; O='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.14); seed,n=int(sys.argv[1]),int(sys.argv[2]); LOOKS=240; dev='cuda'
    @torch.no_grad()
    def live(m,how):
        W=Worlds(n,seed); g=np.random.default_rng(seed+1); five=torch.from_numpy(W.five).to(dev).long(); I=torch.arange(n,device=dev); h=m.fresh(n,dev); mem=m.start(n,dev); now=np.zeros(n,int); D=[]; TH=[]; EF=[]; last=None; q=None; prev=None
        for t in range(LOOKS):
            if t%8==0:
                if how=='even': c=np.zeros((n,5)); [np.add.at(c,(np.arange(n),x),1) for x in D]; now=(c+g.random((n,5))*.5).argmin(1)
                elif how!='restless' and t>=8:
                    f=np.log(q+1e-3); f=(f-f.mean(1,keepdims=True))/(f.std(1,keepdims=True)+1e-4); f=np.stack([x[g.permutation(5)] for x in f]) if how[:3]=='cut' else f; now=(f*float(how[3:])+g.gumbel(size=(n,5))).argmax(1)
                else: now=g.integers(0,5,n)
            e_,a_,th=W.step(now); D.append(now.copy()); TH.append(th); EF.append(0 if prev is None else (np.abs(e_.astype(np.int16)-prev).max(3)>40).sum((1,2))); prev=e_.astype(np.int16); e,a=torch.from_numpy(e_).to(dev)[None],torch.from_numpy(a_).to(dev)[None]; d=five[I,torch.from_numpy(now).to(dev)][None]
            with torch.autocast('cuda',torch.bfloat16):
                v,b=m.sense(e,a,last); y,h=m.live(v,b,h,did=d); tr=m.lay(mem,y,v,d)
                if t%8==7: q=m.effect(y[-1],five,tr,e[0],last).float().cpu().numpy()
            h=h.float(); mem=m.keep(tr); last=e[0]
        T=W.exam(); W.end(); ok=(T.max(1)>=6)&(T.max(1)>T.min(1)); pr=np.array([np.mean([.5 if q[i,x]==q[i,y_] else (q[i,x]>q[i,y_])==(T[i,x]>T[i,y_]) for x in range(5) for y_ in range(x) if T[i,x]!=T[i,y_]] or [np.nan]) for i in range(n)]); pr[~ok]=np.nan
        D=np.stack(D); c=np.stack([(D==j).mean(0) for j in range(5)],1); ent=-(c*np.log(c+1e-9)).sum(1)/np.log(5); return pr,ent,np.stack(TH).sum(0)*100,np.stack(EF[1:]).mean(0),c.max(1)
    se=lambda v:np.nanstd(v)/np.isfinite(v).sum()**.5
    for ch in sys.argv[3:]:
        m=Where().cuda(); m.load_state_dict(torch.load(O+ch+'.pt',weights_only=True)); m.eval(); B=None; t0=time.time()
        for how in ('restless','even','own1','own3','cut3'):
            r=live(m,how); B=B or r; s=lambda k:f'{np.nanmean(r[k]):.3g} ({np.nanmean(r[k]-B[k]):+.3g}+-{se(r[k]-B[k]):.2g})'; print(f'{ch} {how:9s}| knows its movements {s(0)} | dots changing a look {s(3)} | things pushed, cm {s(2)} | evenness {r[1].mean():.2f}, most-used movement {r[4].mean():.2f} | {time.time()-t0:.0f} s',flush=True)
if __name__=='__main__': main()
