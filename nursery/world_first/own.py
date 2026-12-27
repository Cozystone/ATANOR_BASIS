"""Step three, second half, first look: a hand that moves for its own reasons.  No reward, no score, nothing learns from it.
What an infant of four to eight months does (Piaget's secondary circular reaction; Rovee-Collier's mobile): something happens, it was my doing, I bring it about again; after a while I am done with it.
Here: every stroke that has ended leaves how much came of it and how far that was its own doing (the change bears the mark of the movement made more than of its other four, by its own foresight).  The moment that stands out most comes back to mind, and the hand goes there.  What has just been wanted grows stale and comes back slowly.
Given by the designer: that such a moment comes back, that it grows stale (half, back in about 30 s), a stroke of 8 looks, that before anything stands out the hand is restless.  Which moment, which movement: its own life.
how: 'picture' takes the movement whose foreseen change comes nearest to the moment wanted; 'repeat' makes the movement it had made then; 'restless' the hand it was reared with.
cut=True: the same mind, the same rule, but its hand is not joined to the world: it sees the film of another life in the same world.  The twin tells how much comes from being the cause."""
import sys, pickle, time, numpy as np, torch, torch.nn.functional as F; from worlds import KEPT; from bodies import Body; from strokes import Strokes
D='D:/ATANOR-experiments/world-first/out/'; N8=8; K=1
def effects(w,hold=8):
    """what each of the five really does from here, against the first that rests or else their mean picture (for the examiner only)"""
    st=w.ale.cloneState(include_rng=True); tail=w.tail.copy(); L=[]
    for i in range(5):
        w.ale.restoreState(st); w.tail=tail.copy()
        for _ in range(hold): f=w.move(i)[0]
        L.append(f.astype(int))
    w.ale.restoreState(st); w.tail=tail.copy(); L=np.stack(L); med=np.median(L,0); return (np.abs(L-med).max(3)>40).sum((1,2)).astype(float)
@torch.no_grad()
def live(m,names,seed,n,looks,how='picture',film=None):
    g=np.random.default_rng(seed); W=[Body([names[i%len(names)]],int(g.integers(1<<30)),True) for i in range(n)]
    for w in W: w.left=10**9; w.rest=.1
    five=torch.tensor(np.stack([w.name5 for w in W])); h=m.fresh(n,'cpu'); mem=m.start(n,'cpu'); I=torch.arange(n); now=np.array([w.now for w in W]); last=None
    if film is not None: g=np.random.default_rng(seed+999); now=g.integers(0,5,n)      # the twin's own first movements; with the same ones it lived the very same life, and told nothing (12-28)
     V=[]; Q=[]; M=[]; P=[]; tired=torch.zeros(n,0); film_=[]; eff=[]; made=[]; wanted=0; asked=0
    for t in range(looks):
        if film is None: o=[w.move(int(k)) for w,k in zip(W,now)]; E=np.stack([x[0] for x in o]); A=np.stack([x[1] for x in o])
        else: E,A=film[t]
        film_.append((E,A)); made.append(now.copy()); d=five[I,torch.from_numpy(now)][None]
        e,a=torch.from_numpy(E)[None],torch.from_numpy(A)[None]; v,s=m.sense(e,a,last); y,h=m.live(v,s,h,did=d); tr=m.lay(mem,y,v,d); q=torch.stack([m.coming(m.about(y[0],five[:,j],tr).float(),K) for j in range(5)],1); mem=m.keep(tr); last=e[0]; V.append(v[0].float()); Q.append(q); M.append(torch.from_numpy(now.copy()))
        if film is None and t%120==119: eff.append(np.stack([effects(w) for w in W]))
        if (t+1)%N8: continue
        if t>=N8:      # a stroke has ended: how much came of it, and was it mine
            dv=V[-1]-V[-1-N8]; c=m.came(dv); s5=torch.einsum('bjz,bz->bj',Q[-1-N8],c); k=M[-1]; mine=s5[I,k]-(s5.sum(1)-s5[I,k])/4; P.append((dv.norm(dim=1)*mine.clamp(min=0),V[-1],k)); tired=torch.cat([tired*np.exp(-N8/225),torch.zeros(n,1)],1)
        nxt=np.array([0 if g.random()<.1 else g.integers(5) for _ in range(n)])
        if how!='restless' and len(P)>=5:
            G=torch.stack([p[0] for p in P[-32:]],1)*torch.exp(-tired[:,-32:]*1.0); top,i=G.max(1); Z=torch.stack([p[1] for p in P[-32:]],1)[I,i]; kk=torch.stack([p[2] for p in P[-32:]],1)[I,i]
            pick=torch.einsum('bjz,bz->bj',Q[-1],m.came(Z-V[-1])).argmax(1) if how=='picture' else kk; ok=(top>0).numpy(); nxt=np.where(ok,pick.numpy(),nxt); asked+=n; wanted+=ok.sum(); off=tired.shape[1]-min(32,tired.shape[1])
            like=F.cosine_similarity(torch.stack([p[1] for p in P[-32:]],1)-V[-1][:,None],(Z-V[-1])[:,None],dim=2).clamp(min=0); tired[:,off:]+=.7*like*torch.from_numpy(ok)[:,None]      # the wanted one and those like it grow stale
        now=nxt
    return film_,(np.stack(eff) if eff else None),np.stack(made),wanted/max(asked,1)
def read(made,eff):
    """share of strokes given to the movements that really do something here (each world's five by their mean effect), by quarter of the stay"""
    e=eff.mean(0); r=e/np.maximum(e.sum(1,keepdims=True),1e-9); s=np.take_along_axis(np.broadcast_to(r,(len(made),)+r.shape),made[...,None],2)[...,0]*5; q=len(made)//4; ok=e.sum(1)>0; return [float(s[i*q:(i+1)*q][:,ok].mean()) for i in range(4)],s[2*q:].mean(0)[ok]
if __name__=='__main__':
    torch.set_num_threads(10); m=Strokes().eval(); m.load_state_dict(torch.load(D+sys.argv[1]+'.pt',weights_only=True,map_location='cpu')); n,looks,seed=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); t0=time.time(); R={}
    for how in ('restless','repeat','picture'):
        film,eff,made,w=live(m,KEPT,seed,n,looks,how); a,s=read(made,eff); print(f'{how:9s} joined: weight on movements that do something, by quarter (even hand 1.00):',' '.join('%.2f'%x for x in a),'+-%.2f'%(s.std()/len(s)**.5),f'| a moment stood out {w:.2f} | {time.time()-t0:.0f} s',flush=True); R[how]=(eff,made)
        if how!='restless': _,_,cut,w2=live(m,KEPT,seed,n,looks,how,film=film); b,s2=read(cut,eff); print(f'{"":9s} cut:   ',' '.join('%.2f'%x for x in b),'| joined less cut in the second half %+.2f +- %.2f | stood out %.2f'%((s-s2).mean(),(s-s2).std()/len(s)**.5,w2),flush=True); R[how+'_cut']=(eff,cut)
    pickle.dump(R,open(D+f'own_{seed}.pkl','wb'))
