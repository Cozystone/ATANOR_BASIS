"""EVERY BODY ITS OWN BRAIN.  Many small brains, each born different ; nothing in here is good or bad, there is no reward and no penalty ; death takes away, the grown-up hand on, a little changed.
FOUNDER 12-31: "a strange loop that keeps changing and refers to itself, possibilities left wide open like mutations, then squeezed hard, like an artificial diamond" ; "neural mutations, so many that one of them lives" ; "perhaps it does not FEEL: in hunger, in danger, no alarm".
BRAIN     eye (the founder's newborn eye, 27 channels brought to 4 x 4) + gaze + its own last doing + its own last STIR -> up to H cells that hold on (each its own pace) -> 43 doings and one more number, the STIR m.
LOOP      while it lives its links change by  m * rate * (A trace + B before + C after)  : m comes out of the brain itself, so the brain says when the brain changes, and the changed brain says the next m.  (Soltoggio 2008, Miconi 2019, Najarro & Risi 2020: the thought is not new.)
FEELING   what the body lacks (health, food, drink, wakefulness) does not come in as something to read.  It washes over ALL cells like a hormone: how strongly each cell answers, how loose the hand is, how fast the links change ; it adds nothing to any cell of itself (na 05:05).  WHAT it does is drawn by lot at birth, both ways: hunger may stir one and lull another.  Nobody writes that lack is bad.
BIRTH     all of it varies: links, cells there or not, paces, the law by which links change, the wash of lack, how much of what was LIVED is handed on, and how much a newborn differs (the way of changing changes too: Rechenberg, Schwefel).  1 in 100 is wholly new.
PRESSURE  only the grown-up have children: the parent is drawn evenly among those who are older than 4 in 5 of the dead became (per land half) ; first a LINE is drawn among those that have a grown body, then the body, so that many lines stay (na 05:05).  So the bar rises by itself as they live longer.  A DIAL WE TURNED, told.
GROUPS    places by turns, same world, same hour:  0 felt    1 cut (the same, only the wash is not there ; the picture still darkens)    2 lot (felt, but who is lost and who is copied is by lot, in a bank apart from the bodies ; what was lived is handed on there too)
COAL=k    no births from births: 1,152 brains drawn by lot, each lives k lives with the wash and k without, in fresh lands: how much of a life's length belongs to the brain ?
python herd.py NAME SEED DOINGS(millions)   env PORT H SAY"""
import sys,os,time,json,math,torch,numpy as np,torch.nn.functional as F; torch.set_num_threads(1)
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE+'/..',HERE]; from door import *; from child import canvas,eyeof; from door_fast import Wide; from eye_fast import Look
E_=lambda k,d: type(d)(os.environ.get(k,d)); NAME,SEED,MIL=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); dev='cuda'; H,SAY,GROWN,NEW=E_('H',64),E_('SAY',1000000),E_('GROWN',.8),E_('NEW',.01); torch.manual_seed(SEED); rng=np.random.default_rng(SEED); G3=['felt','cut','lot']; half=torch.half
d=Wide(E_('PORT',8851)); N=d.N; A_=43; I=432+2+44+1+1; O=A_+1; n3=N//3; grp=np.arange(N)%3; wild=np.arange(N)<N*E_('BEASTS',0.); idx=torch.arange(N,device=dev)
# genes, one row a body:  0-2 rates (log10) in rec out | 3-11 A B C for each | 12 trace | 13 decay (log10) | 14 heat | 15 handed on | 16 log10 of the change at birth | 17-20 lack -> hand | 21-24 lack -> pace of change
MU=torch.tensor([-2.5]*3+[0.]*9+[1.,-2.5,1.,-1.,-1.3]+[0.]*8,device=dev); SD=torch.tensor([1.]*3+[1.]*9+[1.5,1.,.7,1.5,.5]+[1.]*8,device=dev); g_=torch.Generator(device=dev).manual_seed(SEED+5); R=lambda *s: torch.randn(*s,device=dev,generator=g_); U=lambda *s: torch.rand(*s,device=dev,generator=g_)
FAN=dict(wi=I**-.5,wr=H**-.5,wo=H**-.5)
def anew(k):
    gain=lambda: torch.exp(.7*R(k,1,1)); al=(U(k,H)<(.2+.8*U(k,1))).float(); return dict(wi=(R(k,I,H)*FAN['wi']*gain()).to(half),wr=(R(k,H,H)*FAN['wr']*gain()).to(half),wo=(R(k,H,O)*FAN['wo']*gain()).to(half),g=MU+SD*R(k,25),b=R(k,H)*.5,tau=R(k,H)*1.5,K=R(k,H,4)*torch.exp(R(k,1,1)-.7),al=al)
def child(D,src,lived=None):      # a little changed ; how much is itself handed on and changed
    k=len(src); o={q:v[src].clone() for q,v in D.items()}; o['g'][:,16]=(o['g'][:,16]+.15*R(k)).clamp(-3,0); s=10**o['g'][:,16]; keep=o['g'][:,16].clone(); o['g']+=s[:,None]*SD*R(k,25); o['g'][:,16]=keep
    for q in('wi','wr','wo'):
        w=o[q].float()
        if lived is not None: w+=torch.sigmoid(o['g'][:,15])[:,None,None]*(lived[q][src].float()-w)
        few=10**(-2*U(k,1,1)); o[q]=(w+R(*w.shape)*FAN[q]*s[:,None,None]*3*(U(*w.shape)<few)).clamp(-8,8).to(half)
    for q,z in(('b',.5),('tau',1.5),('K',.7)): o[q]+=R(*o[q].shape)*s.view(-1,*[1]*(o[q].ndim-1))*z
    f=(U(k,1)<.15)*(U(k,H)<1.5/H); o['al']=torch.where(f,1-o['al'],o['al']); return o
D=anew(N); L={q:D[q].clone() for q in('wi','wr','wo')}; T={q:torch.zeros_like(D[q]) for q in L}; Lot=torch.from_numpy(np.flatnonzero(grp==2)).to(dev); Bank={q:v[Lot].clone() for q,v in D.items()}; feels=torch.from_numpy((grp!=1).astype(np.float32)).to(dev)
h=torch.zeros(N,H,device=dev); hp=h.clone(); a=torch.full((N,),43,device=dev); m=torch.zeros(N,device=dev); wash=torch.zeros(N,4,device=dev); x=torch.zeros(N,I,device=dev); post=torch.zeros(N,O,device=dev)
line=np.arange(N); deep=np.zeros(N,int); bl,bd=line[grp==2].copy(),deep[grp==2].copy(); own=np.flatnonzero(grp==2); ent=np.full(N,-1); ent[own]=np.arange(len(own)); BL={q:Bank[q].clone() for q in L}      # own: the body born with this entry (-1: gone, its lived links stand in BL) ; ent: the entry of this body
n=said=0; new=N; V=eyeof(N,dev,SEED); pic,_,our=d.now; look=Look(V); e,at=look.first(d.pin); S=[]
pool=lambda e: F.avg_pool2d(e,4).flatten(1)
for t in range(120):      # what is usual, taken once from the first moments of dice, never touched again
    pic,y,our=d.do(rng.integers(43,size=N)); e,at=look.go(d.pin); S.append(pool(e).cpu()) if t%3==0 else 0
    if (y>0).any(): look.reborn(torch.from_numpy(np.flatnonzero(y)).to(dev))
S=torch.cat(S); mu,sd=S.mean(0).to(dev),S.std(0).clamp(min=.02).to(dev); del S
@torch.no_grad()
def live(e,at,wash):      # one moment: links first change by the stir she has now about what she just did, then she feels, stirs and acts
    global h,hp,a,m,x,post
    g=D['g']; w=wash*feels[:,None]; xn=torch.cat([((pool(e)-mu)/sd).clamp(-4,4),at*4-2,F.one_hot(a,44).float()*2,m[:,None]*2,torch.ones(N,1,device=dev)],1)
    u=torch.bmm(xn[:,None].to(half),L['wi'])[:,0].float()+torch.bmm(h[:,None].to(half),L['wr'])[:,0].float()+D['b']; u=u*torch.exp((D['K']*w[:,None]).sum(2)).clamp(.1,8); al=torch.sigmoid(D['tau']); hn=((1-al)*h+al*torch.tanh(u))*D['al']; o=torch.bmm(hn[:,None].to(half),L['wo'])[:,0].float(); mn=torch.tanh(o[:,43])
    r=mn[:,None]*10**g[:,:3].clamp(-6,-.5)*torch.exp((g[:,21:25]*w).sum(1)).clamp(.1,10)[:,None]; dec=10**g[:,13].clamp(-5,-.5)
    for i,(q,pre,po) in enumerate((('wi',x,h),('wr',hp,h),('wo',h,post))):      # T: what went together of late ; the stir now says whether it stays
        A,B,C=(g[:,3+3*i:6+3*i]*r[:,i:i+1]*FAN[q]).to(half).unbind(1); W=L[q]; W.add_((D[q]-W)*dec[:,None,None].to(half)); W.addcmul_(T[q],A[:,None,None]).add_((pre.to(half)*B[:,None])[:,:,None]).add_((po.to(half)*C[:,None])[:,None]).clamp_(-8,8)
    p=(o[:,:43]*torch.exp(g[:,14]+(g[:,17:21]*w).sum(1)).clamp(.02,50)[:,None]); an=(p-(-torch.rand_like(p).clamp(1e-9,1-1e-7).log()).log()).argmax(1); pn=torch.cat([F.one_hot(an,43).float()-p.softmax(1),torch.zeros(N,1,device=dev)],1); tr=torch.sigmoid(g[:,12])[:,None,None].to(half)
    for q,pre,po in(('wi',xn,hn),('wr',h,hn),('wo',hn,pn)): T[q].mul_(tr).add_(torch.bmm(pre[:,:,None].to(half),po[:,None].to(half)))
    hp,h,a,m,x,post=h,hn,an,mn,xn,pn; return an
def note(): return dict(dead=[],land=[],why=[],deeds=[],sip=0,meal=0,asleep=0,n=0,mv=np.zeros((2,2)))
COAL=E_('COAL',0)
MANNER=['the parent itself','as the herd does it','every link, a hundredth part','every link, 3 hundredths','every link, a tenth','every link, 3 tenths','one stream of links, a tenth','one stream of links, all','one cell anew','four cells anew','crossed cell by cell with another good one','the law of change and the paces only']
def kin(M):      # WHAT KIND OF BIRTH BRINGS SOMETHING BETTER?  KIN=coal file of a judge run: its best brain is the parent of all ; brain b is born in the manner b*len(MANNER)//M
    k=M//len(MANNER); assert M==k*len(MANNER); z=torch.load(f"{HERE}/{os.environ['FROM']}",map_location='cpu',weights_only=False); G=z['Gen']; global mu,sd; mu,sd=z['mu'].to(dev),z['sd'].to(dev); Q=np.load(f"{HERE}/{os.environ['FROM'][:-3]}.npy"); Q=Q[Q[:,1]<2]; v=np.array([Q[Q[:,0]==b][:,2].mean() for b in range(len(G['b']))]); o=np.argsort(-v); print('the parent: brain',o[0],'group',G3[o[0]*3//len(v)],'lived',v[o[:8]].round(0),flush=True)
    P={q:w[torch.full((M,),int(o[0]))].clone().to(dev) for q,w in G.items()}; at=lambda j: slice(j*k,(j+1)*k); C=child(P,torch.arange(M,device=dev)); [P[q].__setitem__(at(1),C[q][at(1)]) for q in P]; W3=('wi','wr','wo')
    for j,s in((2,.01),(3,.03),(4,.1),(5,.3)):
        for q in W3: P[q][at(j)]+=(R(*P[q][at(j)].shape)*FAN[q]*s).to(half)
    for j,s in((6,.1),(7,1.)):
        for q in W3: p=P[q][at(j)]; P[q][at(j)]+=(R(k,p.shape[1],1)*R(k,1,p.shape[2])*FAN[q]*s).to(half)
    for j,c in((8,1),(9,4)):
        A=anew(k); w=torch.rand(k,H,device=dev).argsort(1)<c; p={q:P[q][at(j)] for q in P}; p['wi']=torch.where(w[:,None],A['wi'],p['wi']); p['wr']=torch.where(w[:,None]|w[:,:,None],A['wr'],p['wr']); p['wo']=torch.where(w[:,:,None],A['wo'],p['wo']); p['al']=torch.where(w,torch.ones_like(p['al']),p['al'])
        for q in('b','tau'): p[q]=torch.where(w,A[q],p[q])
        for q in p: P[q][at(j)]=p[q]
    oth=torch.from_numpy(o[1+rng.integers(min(20,len(o)-1),size=k)]); A={q:G[q][oth].to(dev) for q in G}; w=torch.rand(k,H,device=dev)<.5; p={q:P[q][at(10)] for q in P}; p['wi']=torch.where(w[:,None],A['wi'],p['wi']); p['wr']=torch.where(w[:,None],A['wr'],p['wr']); p['wo']=torch.where(w[:,:,None],A['wo'],p['wo'])
    for q in('b','tau','al'): p[q]=torch.where(w,A[q],p[q])
    p['K']=torch.where(w[:,:,None],A['K'],p['K']); [P[q].__setitem__(at(10),p[q]) for q in P]
    P['g'][at(11)]+=R(k,25)*SD*.5; P['tau'][at(11)]+=R(k,H)*.7; return P
WHICH=['without the wash','with the wash','with the wash and a STRANGER\'S EYES']
def kept(M):      # THE JUDGE: brains of a herd that has lived (FROM=herd_NAME.pt), a third felt, a third cut, a third by lot, drawn evenly, put as they were BORN into fresh lands ; brain b belongs to group b*3//M
    z=torch.load(f"{HERE}/{os.environ['FROM']}",map_location='cpu',weights_only=False); g=z['grp']; k=M//3; global mu,sd; mu,sd=z['mu'].to(dev),z['sd'].to(dev); p=[torch.from_numpy(rng.choice(np.flatnonzero(g==i),k,replace=False)) for i in(0,1)]; q=torch.from_numpy(rng.choice(len(z['Bank']['b']),k,replace=False)); assert M==3*k
    return {v:torch.cat([z['D'][v][p[0]],z['D'][v][p[1]],z['Bank'][v][q]]).to(dev) for v in z['D']}
if COAL:
    M=E_('BRAINS',N); job=np.array([(b,f) for b in range(M) for f in(0,1) for _ in range(COAL)]); job=job[rng.permutation(len(job))]; CON=[int(c) for c in os.environ.get('CONDS','0,1').split(',')]; job=np.array([(b,f) for b in range(M) for f in CON for _ in range(COAL)]); job=job[rng.permutation(len(job))]; whose=idx.clone(); Gen=(kin(M) if os.environ.get('KIN') else kept(M)) if os.environ.get('FROM') else anew(M); at_=0; cur=np.full(N,-1); age=np.zeros(N,int); old=our.copy(); res=[]; gone=np.ones(N,bool); t0=time.time(); W0=W1=0; sips=np.zeros(N); meals=np.zeros(N); zz=np.zeros(N); fresh=np.zeros(N,bool)
    # the first bodies are half old already: everyone first dies once as dice would, and is born with a brain of the list
    while at_<len(job) or (cur>=0).any():
        lack=torch.from_numpy(((9-our[:,:4])/9).clip(0,1).astype(np.float32)).to(dev); wash+=.15*(lack-wash); act=live(e[whose],at[whose],wash).cpu().numpy(); idle=cur<0; act=np.where(idle,rng.integers(43,size=N),act); pic,y,our=d.do(act); e,at=look.go(d.pin); gone=y>0; age+=1; n+=N; ok=~gone; sips+=(our[:,2]>old[:,2])&ok; meals+=(our[:,1]>old[:,1])&ok; zz+=our[:,5]>0
        if gone.any():
            w=np.flatnonzero(gone); [res.append((int(job[cur[i]][0]),int(job[cur[i]][1]),int(age[i]),int(sips[i]),int(meals[i]),int(zz[i]))) for i in w if cur[i]>=0]; nx=np.arange(at_,min(at_+len(w),len(job))); at_+=len(nx); cur[w]=-1; cur[w[:len(nx)]]=nx; v=w[:len(nx)]; i=torch.from_numpy(w).to(dev)
            if len(v):
                vt=torch.from_numpy(v).to(dev); b=torch.from_numpy(job[nx][:,0]).to(dev); feels[vt]=torch.from_numpy((job[nx][:,1]>0).astype(np.float32)).to(dev); whose[vt]=torch.where(torch.from_numpy(job[nx][:,1]==2).to(dev),(vt+1)%N,vt)      # 2: it sees what ANOTHER body sees (life 05:45)
                for q in D: D[q][vt]=Gen[q][b]
                for q in L: L[q][vt]=Gen[q][b]; T[q][vt]=0
            h[i]=0; hp[i]=0; a[i]=43; m[i]=0; wash[i]=0; x[i]=0; post[i]=0; look.reborn(i); age[w]=0; sips[w]=meals[w]=zz[w]=0
        old=our.copy(); our=our.copy(); old[gone,:4]=9; our[gone,:4]=9
        if n-said>=SAY: said=n; print(f'{n/1e6:6.1f} M {time.time()-t0:5.0f}s | {len(res)} of {len(job)} lives done',flush=True)
    np.save(f'{HERE}/coal_{NAME}.npy',np.array(res)); torch.save(dict(Gen=Gen,mu=mu,sd=sd),f'{HERE}/coal_{NAME}.pt'); R_=np.array(res); print('lives',len(R_),'mean',R_[:,2].mean().round(1),'spread',R_[:,2].std().round(1))
    for f in(c for c in CON if not os.environ.get('KIN')):
        X=np.array([R_[(R_[:,0]==b)&(R_[:,1]==f)][:COAL,2:] for b in range(M)],float); a_=X[...,0]; wi=a_.var(1,ddof=1).mean(); be=max(0,a_.mean(1).var(ddof=1)-wi/COAL); half1,half2=a_[:,::2].mean(1),a_[:,1::2].mean(1); top=np.argsort(-half1)[:max(1,M//100)]
        print(f"{WHICH[f]} : a life {a_.mean():.1f} ; spread within a brain {wi**.5:.1f}, between brains {be**.5:.1f}, share of the brain {be/(be+wi):.3f} ; the best 1 in 100 by half their lives: {half1[top].mean():.0f}, in the OTHER half {half2[top].mean():.0f} ; halves go together {np.corrcoef(half1,half2)[0,1]:.2f} ; sips a life {X[...,1].mean():.2f}, meals {X[...,2].mean():.2f}, asleep {X[...,3].sum()/a_.sum():.2f} ; the best's sips {X[top,1::2,1].mean():.2f} meals {X[top,1::2,2].mean():.2f} asleep {X[top,1::2,3].sum()/X[top,1::2,0].sum():.2f}")
    if os.environ.get('KIN'):
        k=M//len(MANNER); v=np.array([R_[R_[:,0]==b][:,2].mean() for b in range(M)]); sp=np.array([R_[R_[:,0]==b][:,3].mean() for b in range(M)]); base=v[:k]; print(f'the parent {base.mean():.0f}, by luck alone {base.std():.1f} between copies ; {COAL*len(CON)} lives a brain')
        for j,w in enumerate(MANNER): q=v[j*k:(j+1)*k]; print(f"   {w:44s} mean {q.mean():5.0f}  middle {np.median(q):5.0f}  best tenth {np.sort(q)[-max(1,k//10):].mean():5.0f}  best {q.max():5.0f}  better than every copy of the parent {np.mean(q>base.max()):.3f}  sips {sp[j*k:(j+1)*k].mean():.2f}",flush=True)
    if os.environ.get('FROM'):
        for g in range(0 if os.environ.get('KIN') else 3):
            for f in CON: q=R_[(R_[:,0]*3//M==g)&(R_[:,1]==f)]; by=np.array([q[q[:,0]==b][:,2].mean() for b in np.unique(q[:,0])]); print(f"   brains of {G3[g]:4s} {WHICH[f]} : a life {by.mean():.1f} +- {by.std()/len(by)**.5:.1f}, the best brain {by.max():.0f} ; in 1,000 doings: sips {q[:,3].sum()/q[:,2].sum()*1e3:.2f} meals {q[:,4].sum()/q[:,2].sum()*1e3:.2f} asleep {q[:,5].sum()/q[:,2].sum():.2f} ; longest {q[:,2].max()}")
    print('END',flush=True); sys.exit()
W=[note() for _ in G3]; past=[[[250.]*50,[330.]*50] for _ in G3]; t0=time.time(); n=said=0; LOG=[]; age=our[:,7].astype(int); old=our.copy(); born=0
print('HERD',sys.argv,f'{N} bodies, each its own brain of up to {H} cells, {(I*H+H*H+H*O)/1e3:.0f} thousand links ; {n3} felt, {n3} cut, {n3} by lot',flush=True)
while n<MIL*1e6:
    lack=torch.from_numpy(((9-our[:,:4])/9).clip(0,1).astype(np.float32)).to(dev); wash+=.15*(lack-wash); act=live(e,at,wash).cpu().numpy(); pic,y,our=d.do(act); e,at=look.go(d.pin); gone=y>0; age+=1; n+=N; ok=~gone; dw,df=our[:,2]-old[:,2],our[:,1]-old[:,1]; low=np.minimum(old[:,1],old[:,2]); mv=(act>=1)&(act<=4)
    for i,w in enumerate(W):
        c=grp==i; w['n']+=c.sum(); w['sip']+=((dw>0)&ok&c).sum(); w['meal']+=((df>0)&ok&c).sum(); w['asleep']+=(our[:,5]>0)[c].sum()
        for j,z in enumerate((low<=3,low>=7)): w['mv'][j]+=[(mv&z&c).sum(),(z&c).sum()]
    if gone.any():
        w=np.flatnonzero(gone); born+=len(w)
        for i in w:
            q=W[grp[i]]; q['dead'].append(age[i]); q['land'].append(wild[i]); q['deeds'].append(our[i,19:]>0); q['why'].append('drink' if old[i,2]<=0 else 'food' if old[i,1]<=0 else 'tired' if old[i,3]<=0 else 'blow'); past[grp[i]][int(~wild[i])].append(float(age[i]))
        for i in range(3):
            v=w[grp[w]==i]
            if not len(v): continue
            vt=torch.from_numpy(v).to(dev)
            if i<2:
                bar=np.where(wild,*[np.quantile(q[-400:],GROWN) for q in past[i]]); al=np.flatnonzero((grp==i)&ok); up=al[age[al]>=bar[al]]
                if len(up)<8: up=al[np.argsort(-age[al]/bar[al])[:16]]
                ls_=[up[line[up]==l] for l in np.unique(line[up])]; src=np.array([rng.choice(ls_[j]) for j in rng.integers(len(ls_),size=len(v))]); C=child(D,torch.from_numpy(src).to(dev),L); ln,dp=line[src].copy(),deep[src]+1
            else:
                k=v[ent[v]>=0]
                if len(k): j=torch.from_numpy(ent[k]).to(dev); [BL[q].__setitem__(j,L[q][torch.from_numpy(k).to(dev)]) for q in L]; own[ent[k]]=-1; ent[k]=-1
                src,to=rng.integers(len(bl),size=len(v)),rng.choice(len(bl),len(v),replace=False); st=torch.from_numpy(src).to(dev); lv={q:BL[q][st].clone() for q in L}; z=np.flatnonzero(own[src]>=0)
                if len(z): j,b=torch.from_numpy(z).to(dev),torch.from_numpy(own[src[z]]).to(dev); [lv[q].__setitem__(j,L[q][b]) for q in L]
                C=child({q:Bank[q][st] for q in D},torch.arange(len(v),device=dev),lv); c=own[to]; ent[c[c>=0]]=-1; own[to]=v; ent[v]=to; ln,dp=bl[src].copy(),bd[src]+1
            fresh=rng.random(len(v))<NEW
            if fresh.any(): z=anew(int(fresh.sum())); j=torch.from_numpy(np.flatnonzero(fresh)).to(dev); [C[q].__setitem__(j,z[q]) for q in C]; ln[fresh]=np.arange(new,new+fresh.sum()); new+=int(fresh.sum()); dp[fresh]=0
            for q in D: D[q][vt]=C[q]
            for q in L: L[q][vt]=C[q]; T[q][vt]=0
            line[v],deep[v]=ln,dp
            if i==2: tt=torch.from_numpy(to).to(dev); [Bank[q].__setitem__(tt,C[q]) for q in D]; bl[to],bd[to]=ln,dp
        i=torch.from_numpy(w).to(dev); h[i]=0; hp[i]=0; a[i]=43; m[i]=0; wash[i]=0; x[i]=0; post[i]=0; look.reborn(i); age[w]=0
    old=our.copy(); our=our.copy(); old[gone,:4]=9; our[gone,:4]=9      # the row of the dead is not the newborn's: no false meal, no lack handed over
    if n-said>=SAY:
        said=n; print(f'{n/1e6:6.1f} M {time.time()-t0:6.0f}s | {born} brains born so far',flush=True); row=[n,time.time()-t0,born]
        for i,w in enumerate(W):
            c=torch.from_numpy(np.flatnonzero(grp==i)).to(dev); B=D if i<2 else Bank; k=c if i<2 else torch.arange(len(bl),device=dev); g=B['g'][k]; de=np.array(w['dead'] or [0]); la=np.array(w['land'] or [False]); by=[float(de[la==b].mean()) if (la==b).any() else 0. for b in(True,False)]; why={q:round(w['why'].count(q)/max(1,len(w['why'])),2) for q in('drink','food','tired','blow')}; z=np.mean(w['deeds'],0) if w['deeds'] else np.zeros(67); ln=line[grp==i] if i<2 else bl; ls,ct=np.unique(ln,return_counts=True); mv=w['mv'][:,0]/w['mv'][:,1].clip(1)
            row.append([by,float(de.mean()),float(np.quantile(de,.9)),int(de.max()),w['sip']/w['n']*1e3,w['meal']/w['n']*1e3,w['asleep']/w['n'],why,mv.tolist(),z.round(3).tolist(),g.mean(0).tolist(),len(ls),float(ct.max()/len(ln))])
            print(f"   {G3[i]:4s} lives {de.mean():4.0f} (with beasts {by[0]:.0f}, without {by[1]:.0f} ; 1 in 10 over {np.quantile(de,.9):4.0f}, longest {de.max():5d}) | in 1,000 doings: sips {w['sip']/w['n']*1e3:5.2f} meals {w['meal']/w['n']*1e3:5.2f} asleep {w['asleep']/w['n']:.2f} | died of {why} | walks: in need {mv[0]:.2f} when full {mv[1]:.2f} | deeds {z.sum():.2f} | cells {float(B['al'][k].sum(1).mean()):.0f}, change at birth {10**float(g[:,16].mean()):.3f}, links change {10**float(g[:,:3].mean()):.4f}, lived handed on {float(torch.sigmoid(g[:,15]).mean()):.2f}, stir {float(m[c].abs().mean()):.2f}, wash {float(B['K'][k].abs().mean()):.2f} | lines {len(ls)}, largest {ct.max()/len(ln):.2f}, {(deep[grp==i] if i<2 else bd).mean():.0f} births deep",flush=True)
        LOG.append(row); json.dump(LOG,open(f'{HERE}/herd_{NAME}.json','w')); W=[note() for _ in G3]; past=[[q[-400:] for q in p] for p in past]
        torch.save(dict(D=D,Bank=Bank,grp=grp,age=age,line=line,deep=deep,mu=mu,sd=sd,n=n,argv=sys.argv),f'{HERE}/herd_{NAME}.tmp'); os.replace(f'{HERE}/herd_{NAME}.tmp',f'{HERE}/herd_{NAME}.pt')
print('END',flush=True)
