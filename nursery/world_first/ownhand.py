"""Is choosing worth anything?  (12-29)  Sixteen movements under sixteen names, one joint one way each; 60 strokes of 8 looks.  After stroke 30, half of the names come to mean other movements; nothing tells it.
At some moments the life is stopped and each of the sixteen is tried from that very posture (then all is put back): how much of what they do was foreseen.
Hands:  lot  by lot | turn  the name least tried so far (no brain) | peek  NOT a hand that could live: it is told, before every stroke, which name the brain is most wrong about just now.  A ceiling for choosing.
python ownhand.py SEED LIVES BRAIN HANDS..."""
import os; os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
import sys,time,numpy as np,tiny; NN,ST,CH=16,60,30; ASK=(8,16,24,30,34,38,44,52,60)
def worker(c,seeds,s0):
    import toddler as Q; sh=Q.Shapes(s0,eyes=False); L=[]
    for sd in seeds: w=Q.Toddler(sh,sd); w.left=10**9; g=np.random.default_rng(10**10+sd); p=g.permutation(32); L.append((w,np.stack([p//2,(p%2)*2-1],1),np.sort(g.permutation(NN)[:NN//2]))); w.real=L[-1][1][:NN].copy()
    while True:
        k=c.recv()
        if k is None: return
        do,x=k
        if do=='first': c.send(np.stack([np.stack([tiny.feel(w.look(None,False)) for _ in range(8)]) for w,_,_ in L]))
        elif do=='go': c.send(np.stack([np.stack([tiny.feel(w.look(int(a),False)) for _ in range(8)]) for (w,_,_),a in zip(L,x)]))
        elif do=='change': [w.real.__setitem__(h,p[NN:NN+NN//2]) for w,p,h in L]; c.send(np.stack([np.isin(np.arange(NN),h) for _,_,h in L]))
        elif do=='ask':
            R=[]
            for w,_,_ in L:
                st=w.save(); r=[]
                for i in range(NN):
                    w.load(st)
                    for _ in range(8): o=w.look(i,False)
                    r.append(tiny.feel(o))
                w.load(st); R.append(np.stack(r))
            c.send(np.stack(R))
class World:
    def __init__(s,seed,n,procs=int(os.environ.get('PROCS','10'))):
        import multiprocessing as mp; s.c=[]
        for q,k in enumerate(np.array_split(np.arange(n),min(procs,n))): a,b=mp.Pipe(); mp.Process(target=worker,args=(b,[seed*1_000_000+int(i) for i in k],seed*1000+q),daemon=True).start(); s.c.append((a,len(k)))
    def __call__(s,do,x=None):
        i=0
        for a,n in s.c: a.send((do,None if x is None else x[i:i+n])); i+=n
        return np.concatenate([a.recv() for a,_ in s.c])
    def end(s): [a.send(None) for a,_ in s.c]
class Mind:
    """keeps, stroke by stroke, with as many names as wanted: the same links as in longbrain.py"""
    def __init__(s,m,n,names=NN):
        import torch; s.t=torch; s.m=m; s.n=torch.arange(n); s.blank=m.none.expand(n,names,-1).float(); s.cur=s.blank; s.kept=[]; s.Ek=[]; s.Ec=s.Eb=torch.zeros(n); s.h=None; s.last=None; s.k=0
    def live(s,B):      # eight looks, n x 8 x 54, as the child feels them
        t,m=s.t,s.m; b=t.from_numpy(B.astype(np.uint8)).float()/64; b=t.cat([b[...,:32]-2,b[...,32:]],-1); p=t.cat([b[:,:1] if s.last is None else s.last,b[:,:-1]],1); o,s.h=m.g(m.i(t.cat([b,4*(b-p)],-1)),s.h); s.last=b[:,-1:]; s.now=m.ln(o[:,-1]).float(); return b[:,-1]
    def sets(s): return s.t.stack([s.cur,s.blank]+s.kept,1),s.t.stack([s.Ec,s.Eb]+s.Ek,1),s.t.cat([s.m.lean[:2],s.m.lean[2:].expand(len(s.kept))])
    def says(s,c): g,u=s.m.bend(c).chunk(2,-1); H=s.now.view(len(s.now),*[1]*(c.dim()-2),-1); return s.m.o(H*(1+g)+u).float()
    def foresee(s):      # of every name: n x names x 38
        F=s.t.nn.functional; m,E,le=s.sets(); q=(le-F.softplus(s.m.sure)*E).softmax(1); return (q[...,None,None]*s.says(m)).sum(1)
    def stroke(s,a,B):
        t,F,m_=s.t,s.t.nn.functional,s.m; n=s.n; h=s.now; e0=s.end; j,k=F.softplus(m_.wt)+.01; su=F.softplus(m_.sure); fa=t.sigmoid(m_.fade); m,E,le=s.sets(); y=s.says(m[n,:,a]); e1=s.live(B); x=t.cat([(e1-e0)[:,:16]*4,(e1-e0)[:,32:]],-1); e=x[:,None]-y; E=fa*E+j*e[...,:16].square().mean(-1)+k*e[...,16:].square().mean(-1); q=(le-su*E).softmax(1)
        cur=(q[...,None,None]*m).sum(1); ee=(q[...,None]*e).sum(1); c=cur[n,a]; v,g=m_.w(t.cat([h,x,ee,c],-1)).float().chunk(2,-1); cur=cur.clone(); cur[n,a]=c+t.sigmoid(g)*(v-c); s.cur=cur; s.Ec=(q*E).sum(1); s.Eb=E[:,1]; s.Ek=[E[:,2+i] for i in range(len(s.kept))]; s.end=e1; s.k+=1
        if s.k%m_.every==0: s.kept=(s.kept+[cur])[-m_.K:]; s.Ek=(s.Ek+[s.Ec])[-m_.K:]
    def first(s,B): s.end=s.live(B)
def truth(A,b): x=(A.astype(np.uint8).astype(np.float32)-b[:,None].astype(np.uint8).astype(np.float32))/64; return np.concatenate([x[...,:16]*4,x[...,32:]],-1)
def life(seed,n,m,hand):
    import torch; W=World(seed,n); g=np.random.default_rng(seed+5); B=W('first'); M=Mind(m,n); M.first(B); C=np.zeros((n,NN)); R={}; ch=None
    with torch.no_grad():
        for k in range(ST+1):
            if k==CH: 
                if k in ASK: R[k]=look(W,M,B)
                ch=W('change'); 
            elif k in ASK: R[k]=look(W,M,B)
            if k==ST: break
            if hand=='lot': a=g.integers(NN,size=n)
            elif hand=='turn': a=(C+g.random(C.shape)*.5).argmin(1)
            elif hand=='peek': y=truth(W('ask'),B[:,-1]); a=np.square(M.foresee().numpy()-y).mean(-1).argmax(1)
            C[np.arange(n),a]+=1; B=W('go',a); M.stroke(torch.from_numpy(a),B)
    W.end(); return R,ch,C
def look(W,M,B): return M.foresee().numpy(),truth(W('ask'),B[:,-1])
def missed(p,y): return np.square(p-y)
if __name__=='__main__':
    import torch,longbrain as L; torch.set_num_threads(int(os.environ.get('TH','4'))); seed,n,nm=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; m=L.net('keeps',dev='cpu'); m.load_state_dict(torch.load(L.O+f'long_{nm}.pt',weights_only=True,map_location='cpu')); m.eval(); t0=time.time(); K={}
    for h in sys.argv[4:]:
        R,ch,C=life(seed,n,m,h); K[h]=(R,ch,C); r=[]
        for k in ASK: p,y=R[k]; f=lambda c:1-missed(p,y)[...,c].sum()/np.square(y[...,c]-y[...,c].mean((0,1))).sum(); r.append((f(slice(0,16)),f(slice(16,38))))
        print(f'{h:6s} joints '+' '.join(f'{x[0]:.3f}' for x in r)+'  skin '+' '.join(f'{x[1]:.3f}' for x in r),round(time.time()-t0),'s',flush=True)
    print('after strokes',ASK,'(half the names change after 30)'); import pickle; pickle.dump(K,open(L.O+f'ownhand_{seed}.pkl','wb'))
