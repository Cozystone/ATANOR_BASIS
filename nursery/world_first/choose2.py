"""The hand chosen by the child itself (plan A, 12-28).  At every moment a movement ends, it pictures what each of its five movements would change, and one is drawn, the likelier the more its foreseen change differs from what its other movements would bring: "if I do this, it will matter".  Its own foresight decides; if it was wrong, the world corrects the foresight, not a score.  No reward, no movement is favoured by name, novelty counts for nothing.
Given by the designer: that a movement is drawn by how much it is foreseen to matter, how sharply (SHARP), and how long a movement is held (the same lot as the restless hand, so that only WHICH is its own).
First question, asked of children already grown: after the same 240 looks in a world never lived, does the life it chose teach the same brain more than a restless hand's life, than going round evenly, and than a plain tally learns from it?
Second look (choose2.py): a movement lasts 8 looks for every hand; sharper choice; and a twin that picks what it foresees to matter LEAST.  python choose2.py SEED LIVES CHILD..."""
import sys,time,numpy as np,multiprocessing as mp
def work(c,names,seeds):
    from bodies import Body; W=[]
    for n,s in zip(names,seeds): w=Body([n],int(s),True); w.left=10**9; w.rest=.1; W.append(w)
    c.send((np.stack([w.name5 for w in W]),[w.name for w in W]))
    while True:
        a=c.recv()
        if a is None: return
        if isinstance(a,str):      # the exam: all five from this very moment, one look
            R=[]
            for w in W:
                st=w.ale.cloneState(include_rng=True); t=w.tail.copy(); r=[]
                for i in range(5): w.ale.restoreState(st); w.tail=t.copy(); r.append(w.move(i)[:2])
                w.ale.restoreState(st); w.tail=t; R.append((np.stack([x[0] for x in r]),np.stack([x[1] for x in r])))
            c.send(R); continue
        o=[w.move(int(i)) for w,i in zip(W,a)]; c.send((np.stack([x[0] for x in o]),np.stack([x[1] for x in o])))
class Worlds:
    def __init__(s,names,n,seed,procs=12):
        g=np.random.default_rng(seed); nm=[names[i%len(names)] for i in range(n)]; sd=g.integers(0,1<<30,n); s.cut=np.array_split(np.arange(n),procs); s.c=[]
        for k in s.cut: a,b=mp.Pipe(); mp.Process(target=work,args=(b,[nm[i] for i in k],sd[k]),daemon=True).start(); s.c.append(a)
        o=[c.recv() for c in s.c]; s.five=np.concatenate([x[0] for x in o]); s.name=sum((x[1] for x in o),[])
    def step(s,a): [c.send(a[k]) for c,k in zip(s.c,s.cut)]; o=[c.recv() for c in s.c]; return np.concatenate([x[0] for x in o]),np.concatenate([x[1] for x in o])
    def exam(s): [c.send('exam') for c in s.c]; o=sum((c.recv() for c in s.c),[]); return np.stack([x[0] for x in o]),np.stack([x[1] for x in o])
    def end(s): [c.send(None) for c in s.c]
def main():
    import torch,torch.nn.functional as F; from worlds import KEPT; from cere import Cere; from change import ChRecalling; O='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.25); seed,n=int(sys.argv[1]),int(sys.argv[2]); LOOKS,SHARP,HOLD=240,8.,17; dev='cuda'
    @torch.no_grad()
    def live(m,how,sharp=SHARP):
        W=Worlds(KEPT,n,seed); g=np.random.default_rng(seed+1); G=torch.Generator(device=dev).manual_seed(seed); five=torch.from_numpy(W.five).to(dev).long(); I=torch.arange(n,device=dev); h=m.fresh(n,dev); mem=m.start(n,dev); hold=np.zeros(n,int); now=np.zeros(n,int); E,D=[],[]; last=None; q=None
        for t in range(LOOKS):
            new=hold<=0
            if new.any():
                if how=='even': c=np.zeros((n,5)); [np.add.at(c,(np.arange(n),x),1) for x in D]; pick=(c+g.random((n,5))*.5).argmin(1)
                elif how[:3]=='own' and q is not None: f=(q-(q.sum(1,keepdim=True)-q)/4).norm(dim=2); f=(f-f.mean(1,keepdim=True))/(f.std(1,keepdim=True)+1e-4); pick=torch.multinomial(torch.softmax(f*float(how[3:]),1),1,generator=G)[:,0].cpu().numpy()
                else: pick=g.integers(0,5,n)
                now=np.where(new,pick,now); hold=np.where(new,8,hold)
            hold-=1; e_,a_=W.step(now); D.append(now.copy()); E.append(e_); e,a=torch.from_numpy(e_).to(dev)[None],torch.from_numpy(a_).to(dev)[None]; d=five[I,torch.from_numpy(now).to(dev)][None]
            with torch.autocast('cuda',torch.bfloat16): v,b=m.sense(e,a,last); y,h=m.live(v,b,h,did=d); tr=m.lay(mem,y,v,d); q=torch.stack([m.coming(m.about(y[0],five[:,j],tr).float()) for j in range(5)],1).float()
            h=h.float(); mem=m.keep(tr); last=e[0]
        X,Y=W.exam(); W.end(); f=[]
        with torch.autocast('cuda',torch.bfloat16): f=m.sense(torch.from_numpy(X).to(dev).flatten(0,1)[None],torch.from_numpy(Y).to(dev).flatten(0,1)[None],last.repeat_interleave(5,0))[0][0].float().view(n,5,-1)
        c=m.came(f-v[0].float()[:,None]); S=torch.einsum('njz,nwz->njw',q,c).cpu().numpy(); E,D=np.stack(E),np.stack(D); kid,tal,wt=np.full(n,np.nan),np.full(n,np.nan),np.zeros(n)
        for i in range(n):
            pr=[(j,k) for j in range(5) for k in range(j) if (np.abs(X[i,j].astype(int)-X[i,k]).max(2)>40).sum()>=6]
            if not pr: continue
            z=F.avg_pool2d(torch.from_numpy(np.concatenate([E[:,i],X[i]])).float().permute(0,3,1,2),2); ch=z[1:LOOKS]-z[:LOOKS-1]; dd=torch.from_numpy(D[1:,i]); M=torch.stack([ch[dd==j].mean(0) if (dd==j).any() else ch[0]*0 for j in range(5)]).flatten(1); w=(z[LOOKS:]-z[LOOKS-1]).flatten(1); Q=(M@w.T).numpy()
            r=lambda A:np.mean([.5+.5*np.sign(A[j,j]+A[k,k]-A[j,k]-A[k,j]) for j,k in pr]); kid[i],tal[i],wt[i]=r(S[i]),r(Q),len(pr)
        cnt=np.stack([(D==j).sum(0) for j in range(5)],1)/LOOKS; ent=-(cnt*np.log(cnt+1e-9)).sum(1)/np.log(5); seen=(np.abs(E[1:].astype(np.int16)-E[:-1]).max(-1)>40).sum((2,3)).mean(0); return kid,tal,ent.mean(),seen.mean(),np.array(W.name)
    def se(v,nm):
        ws=sorted(set(nm)); m_=np.array([np.nanmean(v[nm==w]) for w in ws if np.isfinite(v[nm==w]).any()]); return m_.std(ddof=1)/len(m_)**.5
    for ch in sys.argv[3:]:
        sd=torch.load(O+ch+'.pt',weights_only=True); m=(Cere if any('trust' in k for k in sd) else ChRecalling)().cuda(); m.load_state_dict(sd); m.eval(); R={}; t0=time.time()
        for how in ('restless','even','own1','own3','own-3'):
            R[how]=live(m,how); k,t,e,s,nm=R[how]; b=R['restless']; print(f'{ch} {how:9s} the child {np.nanmean(k):.3f} | plain tally from the same life {np.nanmean(t):.3f} | against the restless hand: child {np.nanmean(k-b[0]):+.3f} +-{se(k-b[0],nm):.3f}, tally {np.nanmean(t-b[1]):+.3f} +-{se(t-b[1],nm):.3f} | evenness of its movements {e:.2f}, dots that moved {s:.0f} | {np.isfinite(k).sum()} lives {time.time()-t0:.0f} s',flush=True)
if __name__=='__main__': main()
