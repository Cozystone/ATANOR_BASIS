"""Tiny brains through long lives in which the body changes, and either comes back or changes again (12-28).  Hill 2 made small.
 gru      as in tiny.py: its links stand still while it lives; all it learns there it must hold in its running state
 plastic  as many links; and some that change while it lives: after every stroke, by how far what it felt was from what it foresaw (error times what was active; as in the cerebellum).  Two sets, one quick to change and to fade, one slow.  Given by me: that there are such links, that rule, two speeds as a start.  Learnt over lives: what drives them, how fast, how lasting
 bodies   some sets of links from the names of its movements to what they mean; each foresees, the one that foresaw well of late speaks and is rewritten (Wolpert and Kawato; Heald, Lengyel, Wolpert)
 keeps    one set of such links, rewritten by a learnt rule; every 12 strokes a copy is laid by (8 at most, the oldest goes); after every stroke it asks which of these, the living one, a kept one or a blank one, has foreseen best of late, and goes on from there.  NOKEEP=1: the same brain, its copies out of reach
 pages    a plain reader of the whole life so far (attention): a ruler, not a candidate
 trees    no brain: the same lives, as many moments, and a page written by me that forgets at three speeds and also asks "when did a movement like this move me like this?", under whatever name
Lesson for the brains: foresee where my joints will be and what my skin will feel 8 looks on.  Half the lives come back to the first body, half go to a third.
python longbrain.py grow KIND BIRTH STEPS | trees | read NAME KIND_BIRTH..."""
import sys,time,os,pickle,numpy as np; O='D:/ATANOR-experiments/world-first/out/'; S=120
def net(kind,H=384,K=192,dev='cuda'):
    import torch,torch.nn as nn,torch.nn.functional as F
    def came(b): x=torch.cat([b[:,7::8,:16]*4,b[:,7::8,32:]],-1).float(); return x[:,1:]-x[:,:-1]      # of every stroke but the first: how joints and skin changed
    class Bodies(nn.Module):
        def __init__(s,h=360,N=int(os.environ.get('SETS','4')),C=96):
            super().__init__(); s.N,s.C=N,C; s.i=nn.Sequential(nn.Linear(108,h),nn.GELU(),nn.Linear(h,h)); s.g=nn.GRU(h,h,2,batch_first=True); s.bend=nn.Linear(C,2*h); s.ln=nn.LayerNorm(h); s.o=nn.Sequential(nn.Linear(h,2*h),nn.GELU(),nn.Linear(2*h,38)); s.none=nn.Parameter(torch.randn(C)*.1)
            s.w=nn.Sequential(nn.Linear(h+38+38+C,h),nn.GELU(),nn.Linear(h,2*C)); s.first=nn.Parameter(torch.arange(N)*-.3); s.sure=nn.Parameter(torch.tensor(3.)); s.fade=nn.Parameter(torch.tensor(1.)); s.wt=nn.Parameter(torch.zeros(2)); s.watch=None
        def forward(s,b,d):
            b=b.float()/64; b=torch.cat([b[...,:32]-2,b[...,32:]],-1); p=torch.cat([b[:,:1],b[:,:-1]],1); h=s.ln(s.g(s.i(torch.cat([b,4*(b-p)],-1)))[0][:,7:-1:8]).float(); a=d[:,8::8]; x=came(b); B,T=a.shape; n=torch.arange(B,device=b.device); m=s.none.expand(B,s.N,5,-1); E=h.new_zeros(B,s.N); R=[]; W=[]; j,k=F.softplus(s.wt)+.01
            for t in range(T):
                c=m[n,:,a[:,t]]; g,u=s.bend(c).chunk(2,-1); H=h[:,t,None]; y=s.o(H*(1+g)+u).float(); q=(s.first-F.softplus(s.sure)*E).softmax(1); R.append((q[...,None]*y).sum(1)); e=x[:,t,None]-y; off=j*e[...,:16].square().mean(-1)+k*e[...,16:].square().mean(-1); E=torch.sigmoid(s.fade)*E+off; q=(s.first-F.softplus(s.sure)*E).softmax(1); W.append(q)
                v,g=s.w(torch.cat([H.expand(-1,s.N,-1),x[:,t,None].expand(-1,s.N,-1),e,c],-1)).chunk(2,-1); c2=c+q[...,None]*torch.sigmoid(g)*(v-c); m=m.clone(); m[n,:,a[:,t]]=c2.to(m.dtype)
            s.watch=torch.stack(W,1).detach(); return torch.stack(R,1)
    class Pages(nn.Module):
        def __init__(s,h=248):
            super().__init__(); s.q=nn.Sequential(nn.Linear(108,h),nn.GELU(),nn.Linear(h,h)); s.n=nn.Embedding(5,h); s.c=nn.Sequential(nn.Linear(92,h),nn.GELU(),nn.Linear(h,h)); s.at=nn.Embedding(S,h); s.t=nn.TransformerEncoder(nn.TransformerEncoderLayer(h,8,4*h,.1,F.gelu,batch_first=True,norm_first=True),3,enable_nested_tensor=False); s.o=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,38))
        def forward(s,b,d):
            b=b.float()/64; b=torch.cat([b[...,:32]-2,b[...,32:]],-1); e=b[:,7:-1:8]; q=torch.cat([e,4*(e-b[:,6:-2:8])],-1); a=d[:,8::8]; x=came(b); T=a.shape[1]; o=s.at.weight[:T]; z=torch.stack([s.q(q)+s.n(a)+o,s.c(torch.cat([x,b[:,15::8]],-1))+s.n(a)+o],2).flatten(1,2); return s.o(s.t(z,mask=torch.triu(torch.ones(2*T,2*T,dtype=torch.bool,device=b.device),1))[:,::2]).float()
    class Keeps(nn.Module):
        def __init__(s,h=360,C=96,K=int(os.environ.get('SLOTS','8')),every=int(os.environ.get('EVERY','12'))):
            super().__init__(); s.K,s.every,s.C=K,every,C; s.i=nn.Sequential(nn.Linear(108,h),nn.GELU(),nn.Linear(h,h)); s.g=nn.GRU(h,h,2,batch_first=True); s.bend=nn.Linear(C,2*h); s.ln=nn.LayerNorm(h); s.o=nn.Sequential(nn.Linear(h,2*h),nn.GELU(),nn.Linear(2*h,38)); s.none=nn.Parameter(torch.randn(C)*.1); s.w=nn.Sequential(nn.Linear(h+38+38+C,h),nn.GELU(),nn.Linear(h,2*C))
            s.lean=nn.Parameter(torch.tensor([1.,-1.,-1.])); s.sure=nn.Parameter(torch.tensor(3.)); s.fade=nn.Parameter(torch.tensor(1.)); s.wt=nn.Parameter(torch.zeros(2)); s.watch=None; s.nokeep=bool(os.environ.get('NOKEEP'))
        def forward(s,b,d):
            b=b.float()/64; b=torch.cat([b[...,:32]-2,b[...,32:]],-1); p=torch.cat([b[:,:1],b[:,:-1]],1); h=s.ln(s.g(s.i(torch.cat([b,4*(b-p)],-1)))[0][:,7:-1:8]).float(); a=d[:,8::8]; x=came(b); B,T=a.shape; n=torch.arange(B,device=b.device); blank=s.none.expand(B,5,-1).float(); cur=blank; kept=[]; Ek=[]; Ec=Eb=h.new_zeros(B); R=[]; W=[]; j,k=F.softplus(s.wt)+.01; su=F.softplus(s.sure); fa=torch.sigmoid(s.fade)
            for t in range(T):
                m=torch.stack([cur,blank]+kept,1); E=torch.stack([Ec,Eb]+Ek,1); le=torch.cat([s.lean[:2],s.lean[2:].expand(len(kept))])-(1e4*(torch.arange(2+len(kept),device=b.device)>1) if s.nokeep else 0)
                c=m[n,:,a[:,t]]; g,u=s.bend(c).chunk(2,-1); H=h[:,t,None]; y=s.o(H*(1+g)+u).float(); q=(le-su*E).softmax(1); R.append((q[...,None]*y).sum(1)); e=x[:,t,None]-y; E=fa*E+j*e[...,:16].square().mean(-1)+k*e[...,16:].square().mean(-1); q=(le-su*E).softmax(1); W.append(F.pad(q,(0,2+s.K-q.shape[1])))
                cur=(q[...,None,None]*m).sum(1); ee=(q[...,None]*e).sum(1); c=cur[n,a[:,t]]; v,g=s.w(torch.cat([h[:,t],x[:,t],ee,c],-1)).float().chunk(2,-1); cur=cur.clone(); cur[n,a[:,t]]=c+torch.sigmoid(g)*(v-c); Ec=(q*E).sum(1); Eb=E[:,1]; Ek=[E[:,2+i] for i in range(len(kept))]
                if t%s.every==s.every-1: kept=(kept+[cur])[-s.K:]; Ek=(Ek+[Ec])[-s.K:]
            s.watch=torch.stack(W,1).detach(); return torch.stack(R,1)
    if kind=='keeps': return Keeps().to(dev)
    if kind in('one','lay','still'): import onenet; return onenet.One(kind).to(dev)
    if kind=='bodies': return Bodies().to(dev)
    if kind=='pages': return Pages().to(dev)
    class M(nn.Module):
        def __init__(s):
            super().__init__(); s.kind=kind; h=H if kind=='gru' else 360; s.i=nn.Sequential(nn.Linear(108,h),nn.GELU(),nn.Linear(h,h)); s.did=nn.Embedding(5,h); s.g=nn.GRU(h,h,2,batch_first=True); s.will=nn.Embedding(5,2*h); s.o=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,2*h),nn.GELU(),nn.Linear(2*h,38))
            if kind!='gru': s.k=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h),nn.GELU(),nn.Linear(h,K)); s.rate=nn.Parameter(torch.tensor([[0.],[-2.]]).repeat(1,38)); s.last=nn.Parameter(torch.tensor([2.,5.]))
        def forward(s,b,d,only=None):
            """b: lives x looks x 54, d: doings.  Out: at the end of every stroke but the last, what each of the five would make it feel (only: the one it then did)"""
            b=b.float()/64; b=torch.cat([b[...,:32]-2,b[...,32:]],-1); p=torch.cat([b[:,:1],b[:,:-1]],1); h,_=s.g(s.i(torch.cat([b,4*(b-p)],-1))+s.did(d)); h=h[:,7:-1:8]; a=d[:,8::8]; W=s.will(a); g,c=W.chunk(2,-1); z=h*(1+g)+c; y=s.o(z).float()
            if s.kind=='gru': return y
            f=F.normalize(s.k(z).float(),dim=-1); x=came(b); N,T=len(b),f.shape[1]; L=[f.new_zeros(N,38,K) for _ in(0,1)]; r=2*s.rate.sigmoid(); q=s.last.sigmoid(); R=[]
            for t in range(T):
                v=f[:,t,:,None]; e=y[:,t]+(L[0]@v)[...,0]+(L[1]@v)[...,0]; R.append(e); w=(x[:,t]-e)[...,None]*f[:,t,None]; L=[L[j]*q[j]+r[j][:,None]*w for j in(0,1)]
            return torch.stack(R,1)
    return M().to(dev)
MIX=bool(os.environ.get('MIX'))      # in half the lessons the names of the movements are reshuffled now and then among three namings that come back; for brains and trees alike
def renamed(d):
    import torch
    if not MIX: return d
    n,v=len(d),d.device; pool=torch.rand(n,3,5,device=v).argsort(2); cut=(torch.rand(n,S,device=v)<.03)&(torch.rand(n,1,device=v)<.5); w=(cut*torch.randint(1,3,(n,S),device=v)).cumsum(1)%3; w=w.repeat_interleave(8,1); return pool[torch.arange(n,device=v)[:,None],w,d]
def page(x):
    """for every stroke k of a life, before it is made: all a page can tell of it"""
    B,D=x; b=B.astype(np.float32); e=b[7::8]; st=e[:-1]; en=e[1:]; a=D[8::8].astype(int); n=len(a); dj=(en-st)[:,:16]; ds=(en-st)[:,32:]; tot=ds.sum(1); lv=en[:,32:].sum(1); t=np.arange(n); R=np.zeros((n,136),np.float32)
    for k in range(n):
        same=a[:k]==a[k]; ag=k-1-t[:k]; now=st[k]; r=[]
        if k and same.any():
            f=((st[:k,:16]-now[:16])**2).sum(1); near=np.exp(-(f-f.min())/(np.median(f)+1e-6)/.3); w4=np.exp(-ag/4.)*same; mh=(w4[:,None]*dj[:k]).sum(0)/(w4.sum()+1e-9); g=((dj[:k]-mh)**2).sum(1)/((mh**2).sum()+25); like=np.exp(-3*g)
            for w in(same*1.,same*np.exp(-ag/8.),same*np.exp(-ag/25.),same*near,same*near*np.exp(-ag/25.),like*near,like*near*np.exp(-ag/40.)): u=w.sum()+1e-9; r+=[(w*tot[:k]).sum()/u,(w*lv[:k]).sum()/u,u]
            w=like*near+1e-9; pl=(w[:,None]*ds[:k]).sum(0)/w.sum(); w=same*near+1e-9; pl2=(w[:,None]*ds[:k]).sum(0)/w.sum(); j=int(np.abs(mh).argmax()); r=np.r_[r,j,mh[j],now[j],pl,pl2,g[same][-3:].mean()]
        else: r=np.zeros(21+3+44+1)
        R[k]=np.r_[r,now,now[32:].sum(),k,np.zeros(136-69-54-2)]
    return R,tot
def load(nms):
    z=[np.load(O+f'long_{n}.npz') for n in nms]; return [np.concatenate([x[k] for x in z]) for k in('B','D','C')]
PH=(('first body, its strokes 1 to 5',0,0,5),('6 to 15',0,5,15),('last 10 before the change',1,-10,0),('second body, 1 to 5',1,0,5),('6 to 15',1,5,15),('16 to 25',1,15,25),('after the second moment, 1 to 3',2,0,3),('4 to 10',2,3,10),('11 to 20',2,10,20))
def spans(C):      # stroke k (0-based, the one made at looks 8k+8..) -> its place
    at=np.stack([np.zeros(len(C),int),C[:,0]//8-1,C[:,1]//8-1],1); k=np.arange(S-1)[None]; return [(k>=at[:,i:i+1]+lo)&(k<at[:,i:i+1]+hi) for _,i,lo,hi in PH]
def table(P,Y,C,ref=None):
    """share of the change of pressing foreseen, by place in the life; doubt over lives"""
    for (nm,*_),m in zip(PH,spans(C)):
        v=((Y-Y[m].mean())**2*m).sum(1); tot=v.mean(); s={k:((Y-p)**2*m).sum(1)/tot for k,p in P.items()}; print(f'   {nm:32s}',' '.join(f'{k} {1-x.mean():.3f}'+('' if ref is None or k==ref else f' ({(s[ref]-x).mean():+.3f}, {(s[ref]-x).mean()/((s[ref]-x).std()/len(x)**.5+1e-12):.1f})') for k,x in s.items()),flush=True)
def says(nm,B,D,dev='cuda'):
    import torch; k,b=nm.split('_')[:2]; m=net(k,dev=dev); globals()['BRAIN']=m; m.load_state_dict(torch.load(O+f'long_{nm}.pt',weights_only=True,map_location=dev)); m.eval(); P=[]; g=torch.Generator().manual_seed(1)
    with torch.no_grad():
        for i in range(0,len(B),100):
            b,d=torch.from_numpy(B[i:i+100]).to(dev),torch.from_numpy(D[i:i+100]).to(dev).long(); p=0
            for _ in range(4): o=torch.argsort(torch.rand(len(d),5,generator=g),1).to(dev); p=p+m(b,o.gather(1,d))[...,16:].sum(-1)/4*64
            P.append(p.cpu())
    return torch.cat(P).numpy()
if __name__=='__main__':
    t0=time.time(); do=sys.argv[1]; REAR=('rear','rear3')
    if do=='grow':
        import torch,torch.nn as nn; kind,birth,N=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); dev=os.environ.get('DEV','cuda'); BS=int(os.environ.get('BS','64')); torch.manual_seed(birth); m=net(kind,dev=dev); print(kind,sum(p.numel() for p in m.parameters()),'links',flush=True); B,D,C=load(REAR if os.path.exists(O+'long_rear3.npz') else ('rear',)); hold=np.arange(len(B))%20==0; Bp,Dp,Cp=load(('practice',)); B3,D3,C3=load(('practice3',)); B,D=[torch.from_numpy(x[~hold]).to(dev) for x in(B,D)]; opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=.02,betas=(.9,.98)); s=0
        for u in range(N):
            for g in opt.param_groups: g['lr']=1e-3*min(1,(u+1)/300)*(.5+.5*np.cos(np.pi*u/N))
            i=torch.randint(len(B),(BS,)).to(dev); b=B[i]; d=torch.argsort(torch.rand(BS,5).to(dev),1).gather(1,renamed(D[i].long()))
            with torch.autocast(dev,torch.bfloat16,enabled=dev=='cuda'): p=m(b,d)
            x=torch.cat([b[:,7::8,:16]*4.,b[:,7::8,32:].float()],-1)/64; x=x[:,1:]-x[:,:-1]; f=lambda c:(p.float()[...,c]-x[...,c]).square().mean()/(x[...,c].square().mean()+1e-3); l=f(slice(16,38))+.3*f(slice(0,16)); s2=f(slice(16,38)).item(); opt.zero_grad(); l.backward(); n=nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step() if torch.isfinite(n) else print('thrown away'); s+=s2
            if (u+1)%max(N//8,1)==0: print(kind,birth,u+1,'foreseen %.3f'%(1-s/max(N//8,1)),round(time.time()-t0),'s',*([] if kind!='plastic' else ['rates',[round(q,2) for q in (2*m.rate.sigmoid()).mean(1).tolist()],'lasting',[round(q,3) for q in m.last.sigmoid().tolist()]]),flush=True); s=0
        torch.save(m.state_dict(),O+f'long_{kind}_{birth}.pt')
        for nm,(b,d,c) in(('comes back',(Bp,Dp,Cp)),('a third',(B3,D3,C3))): e=b[:,7::8,32:].astype(float).sum(2); print('practice,',nm); table({kind:says(f'{kind}_{birth}',b,d,dev)},e[:,1:]-e[:,:-1],c)
    elif do=='trees':
        import multiprocessing as mp; from sklearn.ensemble import HistGradientBoostingRegressor as G; B,D,C=load(REAR if os.path.exists(O+'long_rear3.npz') else ('rear',)); 
        if MIX: import torch; torch.manual_seed(0); B=np.concatenate([B,B]); D=np.concatenate([D,renamed(torch.from_numpy(D).long()).numpy().astype(D.dtype)])
        n=len(B)
        with mp.Pool(int(os.environ.get('PROCS','5'))) as p: r=p.map(page,list(zip(B,D)),chunksize=20)
        X=np.concatenate([x[0] for x in r]); y=np.concatenate([x[1] for x in r]); k=np.repeat(np.arange(n)%8000%20>0,S-1); print(X.shape,round(time.time()-t0),'s',flush=True); best=None
        for l,it,lr in((255,900,.03),(400,1200,.03)):
            f=G(max_iter=it,learning_rate=lr,max_leaf_nodes=l,min_samples_leaf=40,l2_regularization=1,max_features=.3,random_state=0,categorical_features=[21]).fit(X[k],y[k]); s=1-((f.predict(X[~k])-y[~k])**2).mean()/y[~k].var(); print(l,it,'foreseen, lives aside %.3f'%s,round(time.time()-t0),'s',flush=True)
            if best is None or s>best[0]: best=(s,f)
        pickle.dump(best[1],open(O+'long_trees.pkl','wb'))
    else:
        import multiprocessing as mp; f=pickle.load(open(O+'long_trees.pkl','rb')) if os.path.exists(O+'long_trees.pkl') else None; K={}
        for nm in(sys.argv[2],sys.argv[2]+'3'):
            B,D,C=load((nm,)); e=B[:,7::8,32:].astype(float).sum(2); Y=e[:,1:]-e[:,:-1]; P={}
            with mp.Pool(5) as p: r=p.map(page,list(zip(B,D)),chunksize=20)
            X=np.stack([x[0] for x in r]); P['count']=X[...,0]; P['count,forgets']=X[...,3]
            if f: P['trees']=f.predict(X.reshape(-1,X.shape[-1])).reshape(Y.shape)
            for q in sys.argv[3:]: P[q]=says(q,B,D,os.environ.get('DEV','cuda'))
            print('COMES BACK' if nm==sys.argv[2] else 'A THIRD BODY',len(B),'lives'); table(P,Y,C,'trees' if f else 'count,forgets'); K[nm]=(P,Y,C)
        pickle.dump(K,open(O+f'longread_{sys.argv[2]}.pkl','wb'))
