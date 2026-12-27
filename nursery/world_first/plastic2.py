"""Smaller shapes for the part that changes during life: the eye's own cells, each measured against what is usual for it in this life (as nerve cells do), then links made in life.  What many lives may choose is only how much each cell counts, or a narrow bundle.
python plastic2.py keep CHILD LIVES_SEED | exam_keep CHILD WANT_SEED | try LIVES_SEEDS(,) """
import sys,time,pickle,torch,numpy as np,torch.nn as nn,torch.nn.functional as F; from plastic import eye as low,child,strokes_of,O
def cells(m,x):
    f=low(m,x)
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16): return torch.cat([F.adaptive_avg_pool2d(f,4).flatten(1),m.eye.net[9:](f)],1).half()
def usual(A,B):      # B n d: strokes lived; what is usual here and how much it scatters
    q=lambda x:(x.mean(1,keepdim=True),x.std(1,keepdim=True)+.05*x.std((1,2),keepdim=True)); return q(B-A),q(B),q(A)
def seen(A,B,U): return torch.stack([((x-m)/s) for x,(m,s) in zip((B-A,B,A),U)],2)      # B n 3 d
class Plain(nn.Module):
    """rbf links; how much each cell counts is chosen over lives (choose=False: all alike)"""
    def __init__(s,d=3584,choose=True,bundle=0,line=False):
        super().__init__(); s.w=nn.Parameter(torch.zeros(3,d),requires_grad=choose); s.part=nn.Parameter(torch.zeros(3),requires_grad=choose); s.leak=nn.Parameter(torch.tensor(-2.3)); s.sharp=nn.Parameter(torch.tensor(1.5)); s.wide=nn.Parameter(torch.tensor(0.)); s.line=line; s.b=nn.Linear(3*d,bundle,bias=False) if bundle else None
        if bundle: nn.init.normal_(s.b.weight,std=bundle**-.5)
    def map(s,x,drop=0.):
        x=(x*((1.5*torch.tanh(s.w)).exp()*(1.5*torch.tanh(s.part))[:,None].exp())).flatten(2)
        if s.b is not None:
            if drop: x=F.dropout(x,drop)
            x=s.b(x); return x/ (3*3584)**.5
        return x/x.shape[-1]**.5
    def guess(s,X,J,Q,drop=0.):
        X,Q=s.map(X,drop),s.map(Q,drop); Y=F.one_hot(J,5).float()-.2; e=s.wide.clamp(-3,2).exp()/2; k=(lambda a,b:a@b.transpose(1,2)) if s.line else (lambda a,b:torch.exp(-((a*a).sum(2)[:,:,None]+(b*b).sum(2)[:,None]-2*a@b.transpose(1,2)).clamp(min=0)*e)); return k(Q,X)@torch.linalg.solve(k(X,X)+(.02+s.leak.exp())*torch.eye(X.shape[1],device=X.device),Y)*s.sharp.clamp(max=4).exp()
@torch.no_grad()
def exam(l,Z,ns=(15,30,60)):
    l.eval(); R=[]
    for n in ns:
        r=[]
        for S,J,A,W,nm in Z:
            S,J,A,W=[x.cuda()[None].float() for x in (S,J,A,W)]; S,J=S[:,-n:],J[:,-n:].long(); U=usual(S[:,:,0],S[:,:,1]); r.append((l.guess(seen(S[:,:,0],S[:,:,1],U),J,seen(A.expand(-1,5,-1),W,U))[0].argmax(1)==torch.arange(5,device='cuda')).float().mean().item())
        R.append(round(float(np.mean(r)),3))
    l.train(); return R
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.5); torch.manual_seed(0)
    if sys.argv[1]=='keep':
        m=child(sys.argv[2]); z=np.load(O+f'lives_{sys.argv[3]}.npz'); Fr=z['F']; R=[]
        for fl in (0,1): R.append(torch.stack([cells(m,torch.from_numpy(x[:,:,::-1].copy() if fl else x)).cpu() for x in Fr]))
        ch=np.stack([(np.abs(x[1:].astype(int)-x[:-1]).max(-1)>40).sum((1,2))>=6 for x in Fr]); torch.save((torch.stack(R,1),torch.from_numpy(z['J']),torch.from_numpy(ch),list(z['W'])),O+f'cells_{sys.argv[3]}.pt'); print('kept',R[0].shape)
    elif sys.argv[1]=='exam_keep':
        m=child(sys.argv[2]); Z=[]
        for E,A,D,five,BE,BA,nm in pickle.load(open(O+f'want_{sys.argv[3]}.pkl','rb')):
            S=[q for q in strokes_of(D,4,16) if q[2] in five]; k=len(S); f=cells(m,torch.from_numpy(np.concatenate([E[[q[0] for q in S]],E[[q[1] for q in S]],E[-1:],BE[:,-1]]))).cpu(); Z.append((torch.stack([f[:k],f[k:2*k]],1),torch.tensor([list(five).index(q[2]) for q in S]),f[2*k:2*k+1],f[2*k+1:],nm))
        torch.save(Z,O+f'wcells_{sys.argv[3]}.pt'); print('kept',len(Z))
    else:
        C,J,V,W=zip(*[torch.load(O+f'cells_{s}.pt',weights_only=False) for s in sys.argv[2].split(',')]); C,J,V=torch.cat(C),torch.cat(J).cuda(),torch.cat(V).cuda(); W=np.array(sum(W,[])); ws=sorted(set(W)); held=set(ws[::9]); tr=torch.tensor([i for i in range(len(W)) if W[i] not in held]); te=torch.tensor([i for i in range(len(W)) if W[i] in held])[:200]; Z={s:torch.load(O+f'wcells_{s}.pt',weights_only=False) for s in ('7','6')}; print(len(tr),'lives to learn from;',len(te),'in',len(held),'worlds kept out',flush=True)
        if len(C)*C[0].numel()*2<5e9: C=C.cuda()
        def step(l,i,n,drop=0.,fl=0):
            c=C[i.to(C.device),fl].cuda().float(); A,B=c[:,:-1],c[:,1:]; U=usual(A[:,:n],B[:,:n]); x=seen(A,B,U); g=l.guess(x[:,:n],J[i.cuda()][:,:n],x[:,n:],drop); ok=V[i.cuda()][:,n:]; y=J[i.cuda()][:,n:]; return F.cross_entropy(g[ok],y[ok]),(g.argmax(2)==y)[ok].float().mean()
        def out(l):
            l.eval()
            with torch.no_grad(): q=np.mean([step(l,te[k:k+20],45)[1].item() for k in range(0,len(te),20)])
            l.train(); return f'worlds kept out {q:.3f} | wanted, whole strokes 15 30 60: {exam(l,Z["7"])} | restless {exam(l,Z["6"])}'
        for nm,kw,drop,lr,wd in [('all cells alike, line',dict(choose=False,line=True),0,0,0),('cells chosen, rbf',{},0,1e-3,0),('cells chosen, line',dict(line=True),0,1e-3,0),('bundle 256, rbf',dict(bundle=256),.3,1e-3,.1),('bundle 256, line',dict(bundle=256,line=True),.3,1e-3,.1)]:
            l=Plain(**kw).cuda(); print(nm,'|',out(l),flush=True)
            if not lr: continue
            opt=torch.optim.AdamW([p for p in l.parameters() if p.requires_grad],lr,weight_decay=wd); t0=time.time(); a=[]
            for it in range(1500):
                L,h=step(l,tr[torch.randint(len(tr),(24,))],int(torch.randint(10,50,(1,))),drop,int(torch.randint(2,(1,)))); opt.zero_grad(); L.backward(); ok_=torch.isfinite(nn.utils.clip_grad_norm_(l.parameters(),1.)); opt.step() if ok_ else None; a.append(h.item())
                if it%500==499: print(f'   {it+1} own strokes {np.mean(a[-200:]):.3f} |',out(l),f'| {time.time()-t0:.0f} s',flush=True)
            torch.save(l.state_dict(),O+'pl2_'+nm.replace(' ','_').replace(',','')+'.pt')
