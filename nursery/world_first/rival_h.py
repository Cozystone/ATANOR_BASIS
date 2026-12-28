"""The strongest rival without a learnt memory (audit H).  A hand-written page that
 1 asks after every stroke which of the 32 joint/way movements it was (from joint changes; tables learnt on the teaching lives WITHOUT the hidden joints),
 2 keeps a tally name -> movement for every stretch of the past and weighs by evidence whether the present stretch goes on, an old one is back or a new one has begun (beam filter, constant chance of change; not told how many changes, nor when),
 3 looks up what such a movement does: trees read posture, the movement, and a map 'how hard was I pressed at postures like the one it will bring me to' of this life.
 python rival.py fit | try | trees | say NAME (writes rival_NAME.npz: P, lives x 119)          rival(B,D) -> foreseen change of total pressing, lives x 119"""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(v,'1')
import sys,time,pickle,numpy as np,multiprocessing as mp
W='D:/ATANOR-experiments/world-first/'; H_='D:/claude-tmp/claude/s/395610002517/scratchpad/audit_h/'; sys.path.insert(0,W); O=W+'out/'
HAZ,BACK,EPS=.02,.5,.003; EDG=np.r_[-1e9,np.arange(-60,61,4),1e9]; QE=np.arange(-60,61,12)
def load(nms): z=[np.load(O+f'long_{n}.npz') for n in nms]; J=[x['J'] for x in z]; return [np.concatenate([x[k] for x in z]) for k in('B','D','C')]+[np.concatenate([np.concatenate([j,j[:,:1]],1) if j.shape[1]==2 else j for j in J])]      # J is only for telling how well it guesses, never for learning
def strokes(B,D):
    b=B.astype(np.float32); en=b[:,7::8]; st=np.concatenate([b[:,:1],en[:,:-1]],1); pv=np.concatenate([b[:,:1],b[:,6:-2:8]],1); d=en-st; dj=d[:,:,:16]; pd=np.concatenate([dj[:,:1]*0,dj[:,:-1]],1); q=st[:,:,:16]-128; v=st[:,:,16:32]-128
    return q,v,(st-pv)[:,:,:16],pd,dj,D[:,::8].astype(int)
def passf(q,v,l,p): return np.stack([np.ones_like(q),q,v,l,p,q*np.abs(q)/40,np.abs(v)*q/40],-1)
def resid(M,q,v,l,p,dj): return dj-np.einsum('...ik,ik->...i',passf(q,v,l,p),M['w'])
def like(M,r,q):      # log p(what joint j did | moved this way) - log p(the same | left alone)
    n=np.clip(np.digitize(r,EDG)-1,0,len(EDG)-2); u=np.digitize(q,QE); J=np.arange(16); a=np.stack([M['act'][J,k,u,n] for k in(0,1)],-1); p=M['pas'][J,u,n]; L=(a-p[...,None]).reshape(*r.shape[:-1],32); return np.log(np.exp(L-L.max(-1,keepdims=True))+EPS)
def lse(x,ax=-1): m=x.max(ax,keepdims=True); return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def filt(L,a,Hb=20,R=6,haz=HAZ,back=BACK):
    """L lives x strokes x 32, a names -> belief before each stroke, belief after it, chance that the present stretch is an old one come back"""
    N,T=a.shape; n=np.arange(N); X=np.zeros((N,Hb,R,5,32),np.float32); lw=np.full((N,Hb),-1e9); lw[:,0]=0; cur=np.zeros((N,Hb),int); nr=np.ones((N,Hb),int); pre=np.zeros((N,T,32),np.float32); post=pre.copy(); old=np.zeros((N,T),np.float32); r=np.arange(R); hb=np.arange(Hb)
    for t in range(T):
        row=X[n,:,:,a[:,t]]; lp=row-lse(row)[...,None]      # N H R 32
        ex=r<nr[...,None]; isc=r==cur[...,None]; nold=np.maximum(nr-1,0)[...,None]; hz=haz if t else 0
        tr=np.where(isc,np.log(1-hz),np.where(ex,np.log(hz*back+1e-30)-np.log(np.maximum(nold,1)),-1e9)); new=(r==nr[...,None]); tr=np.where(new,np.log(hz*np.where(nold[...]>0,1-back,1.)+1e-30),tr)
        w=lw[...,None]+tr; w-=lse(w.reshape(N,-1))[:,None,None]; pre[:,t]=(np.exp(w)[...,None]*np.exp(lp)).sum((1,2))
        ev=lp+L[:,t,None,None]; s=w+lse(ev); f=s.reshape(N,-1); k=np.argpartition(-f,Hb,1)[:,:Hb]; lw=np.take_along_axis(f,k,1); lw-=lse(lw)[:,None]; h,c=k//R,k%R
        X=X[n[:,None],h]; nr=np.maximum(nr[n[:,None],h],c+1); was=cur[n[:,None],h]; cur=c; X[n[:,None],hb[None],c,a[:,t][:,None]]+=L[:,t,None]
        rw=X[n[:,None],hb[None],c,a[:,t][:,None]]; post[:,t]=(np.exp(lw)[...,None]*np.exp(rw-lse(rw)[...,None])).sum(1); old[:,t]=(np.exp(lw)*(c<nr-1)).sum(1)
    return pre,post,old
def beliefs(M,B,D):
    q,v,l,p,dj,a=strokes(B,D); r=resid(M,q,v,l,p,dj); L=like(M,r,q); pre,post,old=filt(L,a); return pre,post,old,r
def hind(M,B,D):      # with hindsight: forward and backward
    q,v,l,p,dj,a=strokes(B,D); r=resid(M,q,v,l,p,dj); L=like(M,r,q); pre,post,old=filt(L,a); b=filt(L[:,::-1],a[:,::-1])[0][:,::-1]; h=post*(b+1e-4); return pre,post,old,r,h/h.sum(-1,keepdims=True)
def bat(x): f,M,B,D=x; return globals()[f](M,B,D)
def pool(p,f,M,B,D,n=100): r=p.map(bat,[(f,M,B[i:i+n],D[i:i+n]) for i in range(0,len(B),n)],chunksize=1); return [np.concatenate([x[i] for x in r]) for i in range(len(r[0]))]
def fit():
    B,D,C,J=load(('rear',)); B,D,J,C=B[:3000],D[:3000],J[:3000],C[:3000]; q,v,l,p,dj,a=strokes(B,D); F=passf(q,v,l,p); sd=dj.std((0,1)); act=np.zeros(dj.shape+(2,)); lab=np.abs(dj/sd).argmax(-1); I=np.arange(16); M={'w':np.zeros((16,7))}
    P=(np.arange(16)==lab[...,None])*1.; t0=time.time()
    with mp.Pool(6) as pl:
        for it in range(6):
            for i in range(16):
                k=1-P[...,i]; x=F[:,:,i].reshape(-1,7); y=dj[...,i].ravel(); c=np.ones(len(y)); w0=k.ravel()
                for _ in range(5): A=x*(w0*c)[:,None]; M['w'][i]=np.linalg.solve(A.T@x+1e-3*np.eye(7),A.T@y); e=y-x@M['w'][i]; c=1/(1+(e/3)**2)
            r=resid(M,q,v,l,p,dj)
            if it==0: s=np.sqrt(np.median(r**2,(0,1)))+1; z=r/s; lab=np.abs(z).argmax(-1); wy=np.take_along_axis(r,lab[...,None],-1)[...,0]>0; h=np.zeros(lab.shape+(32,)); np.put_along_axis(h,(lab*2+wy)[...,None],1,-1)
            n=np.clip(np.digitize(r,EDG)-1,0,len(EDG)-2); u=np.digitize(q,QE); nb,nu=len(EDG)-1,len(QE)+1; ac=np.zeros((16,2,nu,nb)); pa=np.zeros((16,nu,nb))
            for i in range(16):
                np.add.at(pa[i],(u[...,i],n[...,i]),1-h[...,2*i]-h[...,2*i+1])
                for k in(0,1): np.add.at(ac[i,k],(u[...,i],n[...,i]),h[...,2*i+k])
            G=np.exp(-.5*np.arange(-3,4)**2/1.**2); G/=G.sum(); sm=lambda x:np.apply_along_axis(lambda z:np.convolve(z,G,'same'),-1,x); ac=sm(ac); pa=sm(pa); pool0=ac.sum(2,keepdims=True); pool0/=pool0.sum(-1,keepdims=True); ac=ac+20*pool0+.02; pa=pa+.02
            M['act']=np.log(ac/ac.sum(-1,keepdims=True)); M['pas']=np.log(pa/pa.sum(-1,keepdims=True)); pre,post,old,_,h=pool(pl,'hind',M,B,D); P=h.reshape(*h.shape[:-1],16,2).sum(-1)
            tr=truth(C,J,a); print(it,'told right before %.3f after %.3f in hindsight %.3f'%tuple((x.argmax(-1)==tr).mean() for x in(pre,post,h)),round(time.time()-t0),'s',flush=True)
    # how far a movement carries its joint, by place, for a pace of 1
    M['mean']=np.zeros((16,2,len(QE)+1)); 
    for i in range(16):
        for k in(0,1):
            for z in range(len(QE)+1): g=h[...,2*i+k]*(u[...,i]==z); M['mean'][i,k,z]=((g*r[...,i]).sum()+20*(1 if k else -1)*15)/(g.sum()+20)
    pickle.dump(M,open(H_+'move.pkl','wb'))
def truth(C,J,a):
    J=np.concatenate([J,J[:,:1]],1) if J.shape[1]==2 else J; k=np.arange(120)[None]; g=(k>=C[:,:1]//8)*1+(k>=C[:,1:]//8); j=J[np.arange(len(a))[:,None],g,a]; return j[...,0]*2+(j[...,1]>0)
SG=np.array([-1,1,-1,1,-1,-1,1.]); LEFT,RIGHT,NECK=np.arange(7),np.arange(7,14),np.arange(14,16); TOP=4
def d2(a,b): return np.maximum((a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T,0)
def rows(M,B,D,cand,past,r):
    """one life; cand: strokes 1..119 x c movements; past: what each stroke was judged to have been, right after it"""
    q,v,l,p,dj,a=[x[0] for x in strokes(B[None],D[None])]; b=B.astype(np.float32); P=b[:,:16]-128; K=b[:,32:]; Lv=np.stack([K[:,:10].sum(1),K[:,10:20].sum(1),K.sum(1)],1); T=120; pas=np.einsum('tik,ik->ti',passf(q,v,l,p),M['w']); st=np.r_[0,np.arange(1,T)*8-1]; en=np.arange(T)*8+7; S,E=Lv[st],Lv[en]
    pj,pw=past//2,past%2; rr=np.abs(r[np.arange(T),pj]); ex=np.abs(M['mean'][pj,pw,np.digitize(q[np.arange(T),pj],QE)])+3; out=[]; lt=np.arange(960); ks=np.arange(1,T); seen=lt[None]<(ks*8)[:,None]; age=(ks*8)[:,None]-lt[None]; o0,o1=np.arange(T)[None],ks[:,None]; before=o0<o1
    for c in range(cand.shape[1]):
        m=cand[:,c]; j,w=m//2,m%2; side=np.where(j<7,0,np.where(j<14,1,2)); jt=np.where(j<14,j%7,j-7); i=np.arange(len(ks)); sj=(pj[None]==j[:,None])&before; n=sj.sum(1); pace=((sj*rr).sum(1)+20)/((sj*ex).sum(1)+20); go=M['mean'][j,w,np.digitize(q[ks,j],QE)]*pace; end=q[ks]+pas[ks]; end[i,j]+=go
        F=[jt,side,n,pace,go,ks]
        sd=(side==1)[:,None]; g=np.where((side==1)&(j<14),SG[j%7],1); g=np.where(j<14,g,1); wc=(w*2-1)*g; F+=[wc,q[ks,j]*g,end[i,j]*g,go*g]
        can=lambda x:np.concatenate([np.where(sd,x[:,7:14]*SG,x[:,:7]),np.where(sd,x[:,:7]*SG,x[:,7:14]),x[:,14:16]],1); k22=K[st[ks]]; sk=lambda x:np.concatenate([np.where(sd,x[:,10:20],x[:,:10]),np.where(sd,x[:,:10],x[:,10:20]),x[:,20:]],1); G=[can(q[ks]),can(v[ks]),can(l[ks]),can(end),sk(k22)]
        sw=lambda x:np.where(sd,x[:,[1,0,2]],x); G.append(sw(S[ks]))
        for X in(end,q[ks]):
            res=[]
            for z,(ix,lv) in enumerate(((LEFT,0),(RIGHT,1),(np.arange(16),2))):
                d=d2(X[:,ix],P[:,ix])+1e9*~seen; mn=d.min(1,keepdims=True); f=[mn[:,0]**.5]
                for bw,ag in((60.,1e9),(400.,1e9),(120.,150.)):
                    u=np.exp(-(d-mn)/(bw+.3*mn)-age*seen/ag); us=u.sum(1); f+=[u@Lv[:,lv]/us]
                    if bw==60.: keep=u/us[:,None]
                f.append(us); res.append((np.stack(f,1),keep))
            G+=[np.where(sd,res[1][0],res[0][0]),np.where(sd,res[0][0],res[1][0]),res[2][0]]
            if X is end: pl=np.concatenate([res[0][1]@K[:,:10],res[1][1]@K[:,10:20],res[2][1]@K[:,20:]],1); G.append(sk(pl))
        ds=d2(q[ks],q)+1e9*~before; dlt=E-S
        for same in(sj&(pw[None]==w[:,None]),sj&(pw[None]!=w[:,None])):
            d=np.where(same,ds,1e9); mn=d.min(1,keepdims=True); has=mn[:,0]<1e8; u=np.exp(-(d-mn)/(150+.3*np.minimum(mn,1e6)))*same; us=u.sum(1)+1e-9; G.append(np.where(has[:,None],np.c_[mn[:,0]**.5,sw(u@dlt/us[:,None]),sw(u@E/us[:,None]),same.sum(1)],np.nan))
        out.append(np.concatenate([np.stack(F,1).astype(np.float32)]+[x.astype(np.float32) for x in G],1))
    return np.stack(out,1)
def lives(x):
    M,B,D,teach=x; R=[]; pre,post,old,r,h=hind(M,B,D) if teach else (*beliefs(M,B,D),None)
    for i in range(len(B)):
        past=post[i].argmax(-1); s=B[i,7::8,32:].astype(np.float32).sum(1); y=s[1:]-s[:-1]
        if teach: c=h[i,1:].argmax(-1)[:,None]; R.append((rows(M,B[i],D[i],c,past,r[i])[:,0],y,h[i,1:].max(-1)))
        else: c=np.argsort(-pre[i,1:],1)[:,:TOP]; pc=np.take_along_axis(pre[i,1:],c,1); R.append((rows(M,B[i],D[i],c,past,r[i]),pc,np.c_[old[i,:-1],post[i,:-1].max(-1)],y))
    return [np.stack([x[k] for x in R]) for k in range(len(R[0]))]
def many(M,B,D,teach,procs=6,n=25):
    with mp.Pool(procs) as p: r=p.map(lives,[(M,B[i:i+n],D[i:i+n],teach) for i in range(0,len(B),n)],chunksize=1)
    return [np.concatenate([x[k] for x in r]) for k in range(len(r[0]))]
def second(F,X,pc,ex,B,D,procs=6):
    import longbrain as L; N,T,c,f=X.shape; y=np.stack([m.predict(X.reshape(-1,f)) for m in F]).mean(0).reshape(N,T,c); w=pc/pc.sum(-1,keepdims=True); mix=(w*y).sum(-1)
    with mp.Pool(procs) as p: pg=np.stack([x[0] for x in p.map(L.page,list(zip(B,D)),chunksize=20)])
    return mix,np.concatenate([mix[...,None],y,pc,((w*(y-mix[...,None])**2).sum(-1)**.5)[...,None],ex,X[:,:,0,:],pg],-1).astype(np.float32)
def rival(B,D,f=H_+'rival.pkl',procs=6):
    z=pickle.load(open(f,'rb')); X,pc,ex,_=many(z['M'],B,D,False,procs); mix,Z=second(z['F'],X,pc,ex,B,D,procs); return mix+np.mean([g.predict(Z.reshape(-1,Z.shape[-1])) for g in z['G']],0).reshape(mix.shape)
if __name__=='__main__':
    do=sys.argv[1]; t0=time.time()
    if do=='fit': fit()
    if do=='try':
        M=pickle.load(open(H_+'move.pkl','rb')); B,D,C,J=load(('practice',)); print([ (x.shape,np.isnan(x).mean()) for x in many(M,B[:60],D[:60],True)],time.time()-t0); tr=truth(C,J,D[:,::8].astype(int))
        for nm in('practice','practice3'):
            B,D,C,J=load((nm,)); tr=truth(C,J,D[:,::8].astype(int))
            for hz,bk in((.02,.5),(.02,.2),(.02,.8),(.01,.5),(.04,.5)):
                q,v,l,p,dj,a=strokes(B,D); pre,_,old=filt(like(M,resid(M,q,v,l,p,dj),q),a,haz=hz,back=bk); at=np.arange(120)[None]-C[:,1:]//8; at1=np.arange(120)[None]-C[:,:1]//8; pt=np.take_along_axis(pre,tr[...,None],-1)[...,0]; print(nm,hz,bk,'chance given to the true movement: 1-3 %.3f 4-10 %.3f 11-20 %.3f; last 10 %.3f; second body 6-15 %.3f; thinks an old body is back 4-10 %.3f'%(*[pt[(at>=x)&(at<y)].mean() for x,y in((0,3),(3,10),(10,20))],pt[(at1<0)&(at1>=-10)].mean(),pt[(at1>=5)&(at1<15)].mean(),old[(at>=3)&(at<10)].mean()),round(time.time()-t0),flush=True)
    if do=='trees':
        import warnings; os.environ['OMP_NUM_THREADS']='6'; from sklearn.ensemble import HistGradientBoostingRegressor as G; M=pickle.load(open(H_+'move.pkl','rb')); B,D,C,J=load(('rear','rear3')); n=len(B); aside=np.arange(n)%8000%20==0; two=np.arange(n)%8000%5==1; one=~aside&~two; Fs=[]
        X,y,w=many(M,B[one],D[one],True); f=X.shape[-1]; print(X.shape,round(time.time()-t0),'s',flush=True); X=X.reshape(-1,f); y=y.ravel(); w=np.maximum(w.ravel(),1e-3)**2
        Xh,yh,wh=many(M,B[aside],D[aside],True)
        for s,l,it,lr in((0,255,1000,.03),(1,400,900,.03)): g=G(max_iter=it,learning_rate=lr,max_leaf_nodes=l,min_samples_leaf=40,l2_regularization=1,max_features=.3,random_state=s,early_stopping=False).fit(X,y,sample_weight=w); Fs.append(g); e=(g.predict(Xh.reshape(-1,f))-yh.ravel())**2; print('when the movement is known: foreseen %.3f'%(1-e.mean()/yh.var()),round(time.time()-t0),'s',flush=True); pickle.dump(Fs,open(H_+'first.pkl','wb'))
        del X,y,w,Xh; k=two|aside; X,pc,ex,y=many(M,B[k],D[k],False); mix,Z=second(Fs,X,pc,ex,B[k],D[k]); h=aside[k]; print('mixed %.3f'%(1-((mix-y)[h]**2).mean()/y[h].var()),round(time.time()-t0),'s',flush=True); Gs=[]
        for s,l,it in((0,31,500),(1,63,300)): g=G(max_iter=it,learning_rate=.03,max_leaf_nodes=l,min_samples_leaf=80,l2_regularization=5,max_features=.3,random_state=s,early_stopping=False).fit(Z[~h].reshape(-1,Z.shape[-1]),(y-mix)[~h].ravel()); Gs.append(g); e=mix[h]+g.predict(Z[h].reshape(-1,Z.shape[-1])).reshape(mix[h].shape)-y[h]; print('and mended %.3f'%(1-(e**2).mean()/y[h].var()),round(time.time()-t0),'s',flush=True)
        pickle.dump(dict(M=M,F=Fs,G=Gs),open(H_+'rival.pkl','wb'))
    if do=='say':
        for e in sys.argv[2:]: z=np.load(O+f'long_{e}.npz'); np.savez(H_+f'rival_{e}.npz',P=rival(z['B'],z['D'])); print('said',e,round(time.time()-t0),'s',flush=True)
