"""python exam.py NAME [TRAINCLIPS]     what did it come to notice that nobody taught?  All on the last 1600 clips, never lived; the names of the kinds are used only here.
1 kinds: a straight-line reader on its state over a clip, 309 kinds.  Against the same birth blank, and against the bare senses (small picture + loudness by band).
2 what does this sound like: ears covered all clip long, its foresight of the sound picks the clip's own sound out of 100.
3 the world run backwards: does it foresee worse than forwards?  Share of clips (one half = nothing noticed).  Sight only, ears covered.
4 a strange sound: the clip with another clip's sound: does it foresee sight and sound worse?"""
import sys, csv, time, numpy as np, torch, torch.nn.functional as F; from brain import *
NAME=sys.argv[1]; FROM=None; TR=int(sys.argv[2]) if len(sys.argv)>2 else 9000; D='D:/ATANOR-experiments/world-first/'; DEV='cuda'; torch.cuda.set_per_process_memory_fraction(.25); import live,cv2; ST=live.Store(); _,last=live.kept(); names=[ST.where[i] for i in np.random.default_rng(0).permutation([j for j,(k,_) in enumerate(ST.where) if k=='old'])]; names=[open(D+'parts/old.txt').read().split('\n')[i] for _,i in names]+last; K=len(names); N=K-1600; XE,XA=np.load(D+'data/exam_eye.npy',mmap_mode='r'),np.load(D+'data/exam_ear.npy',mmap_mode='r')      # since 18:36 the scenes come from parts/; the 1600 exam clips are the very same bytes; import os; FROM=0 if os.environ.get('ON')=='lived' else N      # ON=lived: exams 2-4 on clips it did live, to tell not learnt from not carried over
kind={f'{a}_{int(b)}':c for a,b,c,_ in csv.reader(open('D:/atanor_data/vggsound/vggsound.csv',encoding='utf-8'))}; ks=sorted(set(kind.values())); at=lambda n: (lambda a,b: f'{a}_{int(b)}')(*n[:-4].rsplit('_',1)); lab=torch.tensor([ks.index(kind[at(n)]) if at(n) in kind else -1 for n in names]); print('kinds',len(ks),'clips without a name',int((lab<0).sum()))
def clip(j):
    if j>=N: return XE[j-N],XA[j-N]
    e,a=ST.clip(ST.name[names[j]]); return np.stack([cv2.resize(x,(64,64),interpolation=cv2.INTER_AREA) for x in e]),a
from concurrent.futures import ThreadPoolExecutor; ex=ThreadPoolExecutor(8)
def load(i): o=list(ex.map(clip,[int(j) for j in i])); return torch.from_numpy(np.stack([x[0] for x in o])).to(DEV).transpose(0,1),torch.from_numpy(np.stack([x[1] for x in o])).to(DEV).view(len(i),80,10,64).transpose(0,1)
@torch.no_grad()
def run(m,e,a,deaf=False):
    n=e.shape[1]
    with torch.autocast('cuda',torch.bfloat16): v,w=[torch.cat(x) for x in zip(*[m.sense(e[t:t+10],a[t:t+10],e[t-1] if t else None) for t in range(0,80,10)])]; y,_=m.live(v,w,m.fresh(n,DEV),None,torch.ones(80,n,dtype=torch.bool,device=DEV) if deaf else None)
    return y.float(),v.float(),w.float()
def reader(X,Y,Xt,Yt):
    best=0; mu,sd=X.mean(0),X.std(0)+1e-4; X,Xt=((X-mu)/sd).to(DEV),((Xt-mu)/sd).to(DEV); Y,Yt=Y.to(DEV),Yt.to(DEV); cut=len(X)*9//10; out=[]
    for wd in (.003,.03,.3):
        torch.manual_seed(0); W=torch.nn.Linear(X.shape[1],len(ks)).to(DEV); o=torch.optim.AdamW(W.parameters(),1e-3,weight_decay=wd*10)
        for _ in range(25):
            for q in torch.randperm(cut,device=DEV).split(256): l=F.cross_entropy(W(X[q]),Y[q]); o.zero_grad(); l.backward(); o.step()
        with torch.no_grad(): out.append((float((W(X[cut:]).argmax(1)==Y[cut:]).float().mean()),float((W(Xt).argmax(1)==Yt).float().mean()),float((W(Xt).topk(5,1)[1]==Yt[:,None]).any(1).float().mean())))
    return max(out)[1:]      # chosen on clips it lived, read on clips it did not
tr=[i for i in range(min(TR,N)) if lab[i]>=0]; te=[i for i in range(N,K) if lab[i]>=0]; m=Mind().to(DEV).eval(); B=100; res={}
for who in (NAME,NAME+'_blank'):
    m.load_state_dict(torch.load(f'{D}out/{who}.pt',weights_only=True)); X=[]; R=[]
    for i in np.array_split(np.array(tr+te),(len(tr)+len(te))//B): e,a=load(i); y,_,_=run(m,e,a); X.append(torch.cat([y[8:].mean(0),y[8:].std(0)],1).cpu()); R.append(torch.cat([F.avg_pool2d(e.float().mean(0).permute(0,3,1,2),8).flatten(1),e.float().std(0).mean((1,2)),a.float().mean((0,2)),a.float().std((0,2))],1).cpu())
    X,R=torch.cat(X),torch.cat(R); n=len(tr); q=reader(X[:n],lab[tr],X[n:],lab[te]); print(f'{who:16s} 1 kinds: right {q[0]:.3f}, among five {q[1]:.3f}',flush=True)
    if who==NAME: q=reader(R[:n],lab[tr],R[n:],lab[te]); print(f'{"bare senses":16s} 1 kinds: right {q[0]:.3f}, among five {q[1]:.3f}',flush=True)
    hit=n_=0; back=[]; odd=[]
    for b in range(16):
        e,a=load(range(FROM+b*B,FROM+b*B+B)); y,v,w=run(m,e,a,True); _,mk=m.marks(v,w); S=0
        for i,k in enumerate(AHEAD): p=m.ahead(y[8:80-k],2*i+1); S=S+p.mean(0)@F.normalize(mk[8:].mean(0),dim=-1).T
        hit+=int((S.argmax(1)==torch.arange(B,device=DEV)).sum()); n_+=B
        def off(y,v,w,only=None):      # how badly each clip was foreseen, against moments of all hundred clips
            E=m.marks(v,w); s=0
            for i,k in enumerate(AHEAD):
                for z in ((0,1) if only is None else (only,)): P=m.ahead(y[8:80-k],2*i+z); g=E[z][8+k:80]; many=E[z][8::9].flatten(0,1); c=m.warm[2*i+z].clamp(max=4.6).exp(); s=s+(torch.logsumexp(c*P@many.T,2)-c*(P*g).sum(2)).mean(0)
            return s
        eb=e.flip(0); yb,vb,wb=run(m,eb,a,True); back.append(off(yb,vb,wb,0)>off(y,v,w,0))
        y,v,w=run(m,e,a); f=off(y,v,w); y,v,w=run(m,e,a.roll(1,1)); odd.append(off(y,v,w)>f)
    print(f'{who:16s} 2 sound out of 100: {hit/n_:.3f} | 3 backwards noticed {torch.cat(back).float().mean():.3f} | 4 strange sound noticed {torch.cat(odd).float().mean():.3f}',flush=True)
