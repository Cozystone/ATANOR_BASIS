"""Rearing with the hand joined to the mind (plan A, 12-28).  Until now the hand was drawn by lot in helper processes and the mind only looked on.  Here the mind pictures, every 8 looks (about a second), what each of its five movements would change, and moves by that picture; its lesson then comes from the life it chose.
python joined.py NAME BIRTH FROM STRETCHES own|lot        lot: the twin, everything the same but the lot decides
Given by the designer: a movement lasts 8 looks; it is drawn the likelier the more its foreseen change stands apart from its other movements' (SHARP); four in ten movements come by lot in both twins (an infant's own unrest).  No reward.  Only at those moved by lot is it asked which movement it was: about a movement it chose itself it could guess from its own inclination, not from what came."""
import os,sys,pickle,time,numpy as np,multiprocessing as mp
def work(c,n,names,seed):
    from bodies import Body; w=[Body(names,seed+i) for i in range(n)]
    c.send(np.stack([x.name5 for x in w]))
    while True:
        a=c.recv()
        if a is None: return
        T=8; E,A,D,M=np.empty((T,n,64,64,3),np.uint8),np.empty((T,n,10,64),np.uint8),np.empty((T,n),int),np.empty((T,n,5),int)
        for i,x in enumerate(w):
            for t in range(T): M[t,i]=x.name5; E[t,i],A[t,i],D[t,i]=x.move(int(a[i]))
        c.send((E,A,D,M,np.stack([x.name5 for x in w])))
class Joined:
    def __init__(s,n,names,seed,procs=14):
        s.cut=np.array_split(np.arange(n),procs); s.c=[]
        for k in s.cut: a,b=mp.Pipe(); mp.Process(target=work,args=(b,len(k),names,seed*1000+int(k[0])),daemon=True).start(); s.c.append(a)
        s.five=np.concatenate([c.recv() for c in s.c])
    def go(s,a): [c.send(a[k]) for c,k in zip(s.c,s.cut)]
    def come(s): o=[c.recv() for c in s.c]; s.five=np.concatenate([x[4] for x in o]); return [np.concatenate([x[i] for x in o],1) for i in range(4)]
def main():
    import torch,torch.nn as nn,torch.nn.functional as F; from worlds import lived; from change import ChRecalling; from grow import whose5; from live import Store,wander,draw,exam,guess,checkpoint,ThreadPoolExecutor,D as DD,DEV
    NAME,BIRTH,FROM,CH,HOW=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5]; T,P=80,int(os.environ.get('LIVES',64)); C=P//4; SHARP,LOT=2.,.4; say=lambda *x:print(time.strftime('%H:%M:%S'),*x,flush=True); torch.manual_seed(BIRTH); torch.backends.cuda.matmul.allow_tf32=True
    m=ChRecalling().to(DEV)
    if FROM!='blank': m.load_state_dict(torch.load(f'{DD}out/{FROM}.pt',weights_only=True))
    X,Y=pickle.load(open(DD+'out/bodies.pkl','rb')); X,Y=X[:300],Y[:300]; S=Store(); r=np.random.default_rng(BIRTH); W=Joined(P,lived(),BIRTH); I=torch.arange(P,device=DEV)
    dec=[p for n,p in m.named_parameters() if p.ndim>1 and n[:3] not in('did','act') and n[:4]!='will']; ids={id(p) for p in dec}; opt=torch.optim.AdamW([{'params':dec,'weight_decay':.02},{'params':[p for p in m.parameters() if id(p) not in ids],'weight_decay':0}],lr=1,betas=(.9,.98))
    h=m.fresh(P+C,DEV); mem=m.start(P+C,DEV); was=None; L=[]; pool=ThreadPoolExecutor(2)
    def scenes(): j=r.integers(0,len(S.where),C); o=[S.clip(S.where[x]) for x in j]; return np.stack([x[0] for x in o],1),np.stack([x[1] for x in o]).reshape(C,80,10,64).swapaxes(0,1).copy()
    sc=pool.submit(scenes); lot=np.ones(P,bool); nxt=r.integers(0,5,P); W.go(nxt); cnt=np.zeros(3)
    def pick(y,tr):      # its next movement, from its own picture of what each would change
        f5=torch.from_numpy(W.five).to(DEV).long()
        with torch.autocast('cuda',torch.bfloat16): q=torch.stack([m.coming(m.about(y,f5[:,j],tr).float()) for j in range(5)],1).float()
        f=(q-(q.sum(1,keepdim=True)-q)/4).norm(dim=2); f=(f-f.mean(1,keepdim=True))/(f.std(1,keepdim=True)+1e-4); return torch.multinomial(torch.softmax(f*SHARP,1),1)[:,0].cpu().numpy()
    say('START',sys.argv,'weights %.1f M'%(sum(p.numel() for p in m.parameters())/1e6)); t0=time.time()
    for u in range(CH):
        lr=3e-4*min(1,(u+1)/200)*(.02+.98*(.5+.5*np.cos(np.pi*max(0,(u/CH-.5)/.5)))); [x.update(lr=lr) for x in opt.param_groups]
        E,A,D,M,Q=[],[],[],[],[]; hh=h[:,:P].contiguous(); mm={k:v[:,:P] for k,v in mem.items()}; wz=was[:P] if was is not None else None
        for s in range(0,T,8):
            e,a,d,f=W.come(); E.append(e); A.append(a); D.append(d); M.append(f); Q.append(np.repeat(lot[None],8,0)); lot=r.random(P)<LOT; nxt=r.integers(0,5,P)
            if HOW=='own':
                with torch.no_grad():
                    e_,a_,d_=[torch.from_numpy(x).to(DEV) for x in (e,a,d)]
                    with torch.autocast('cuda',torch.bfloat16): v,b=m.sense(e_,a_,wz); y,hh=m.live(v,b,hh,did=d_.long()); tr=m.lay(mm,y,v,d_.long())
                    hh=hh.float(); mm=m.keep(tr); wz=e_[-1]; mine_=pick(y[-1],tr); nxt=np.where(lot,nxt,mine_); cnt+=np.array([(~lot).sum(),0,0])
            W.go(nxt)
        e,a,d0,five,by=[np.concatenate(x) for x in (E,A,D,M,Q)]; w0=np.concatenate([d0[1:],W_next(W,nxt)[None]]); se,sa=sc.result(); sc=pool.submit(scenes); d,w=np.full((T,P+C),18),np.full((T,P+C),18); d[:,:P],w[:,:P]=d0,w0
        e,a,d,w,se,sa,five,by=[torch.from_numpy(x).to(DEV) for x in (e,a,d,w,se,sa,five,by)]; se,sa=wander(se,sa,(0,)+draw(C)); e=torch.cat([e.float(),se],1); a=torch.cat([a.float(),sa],1); z=torch.rand(P+C,device=DEV); shut=(z<.05).expand(T,-1); deaf=((z>=.05)&(z<.25)).expand(T,-1); p=10
        with torch.autocast('cuda',torch.bfloat16): v,b=[torch.cat(x) for x in zip(*[checkpoint(m.sense,e[t:t+p],a[t:t+p],e[t-1] if t else was,use_reentrant=False) for t in range(0,T,p)])]; y0,h2=m.live(v,b,h,shut,deaf,d); tr=m.lay(mem,y0,v*(~shut)[...,None],d); y=m.about(y0,w,tr)
        l,hit=guess(m,y.float(),v.float(),b.float()); cl,ch=m.lesson(y.float(),v.float())
        with torch.autocast('cuda',torch.bfloat16): ml,me=mine_lot(m,y0,v,d,five.long(),tr,by)
        opt.zero_grad(set_to_none=True); (l.mean()+cl+ml).backward(); n=nn.utils.clip_grad_norm_(m.parameters(),1.)
        if torch.isfinite(n): opt.step(); h=h2.detach().float(); mem=m.keep(tr)
        else: say('a broken push thrown away'); h=m.fresh(P+C,DEV); mem=m.start(P+C,DEV)
        was=e[-1].detach(); q=torch.stack([(d[:,:P]==five[...,j]).float().mean(0) for j in range(5)],1); L.append(torch.cat([hit.detach(),ch.detach()[None],me.detach(),(-(q*(q+1e-6).log()).sum(1).mean()/np.log(5))[None]]))
        if (u+1)%(100 if CH>=500 else 10)==0: x=torch.stack(L).mean(0).tolist(); L=[]; say(f'{u+1}/{CH} {(u+1)/(time.time()-t0):.2f}/s | next of 768',' '.join(f'{x[2*i]:.2f}/{x[1+2*i]:.2f}' for i in range(3)),f'| which change next, of 79: {x[-4]:.3f} | which movement of mine (moved by lot): {x[-3]:.3f} (blind {x[-2]:.3f}) | evenness of its movements in 11 s {x[-1]:.3f} | GB {torch.cuda.max_memory_allocated()/1e9:.1f}')
        if (u+1)%500==0 or u+1==CH: say('   which outcome is whose, never lived, after 4 30 120 240:',' '.join(f'{whose5(m,X,k,change=True):.3f}' for k in (4,30,120,240)),'| lived',f'{whose5(m,Y,240,change=True):.3f}'); torch.save(m.state_dict(),f'{DD}out/{NAME}.pt')
    say('END'); os._exit(0)
def W_next(W,nxt): return W.five[np.arange(len(nxt)),nxt]
def mine_lot(m,y,v,d,five,tr,by):
    """change.mine_fair, asked only where the lot moved the hand"""
    import torch,torch.nn.functional as F; B=five.shape[1]; c=m.came(v[1:].float()-v[:-1].float())[:,:B]; live=((v[1:]-v[:-1]).detach().norm(dim=2)>.5)[:,:B]; F5=five[1:]; same=(five[1:]==five[:-1]).all(2); pad=lambda u:torch.cat([torch.cat([u,u[-1:]]),u.new_full((len(y),y.shape[1]-B),18)],1)
    A=torch.stack([(m.coming(m.about(y,pad(F5[...,k]),tr))[:-1,:B]*c).sum(2) for k in range(5)],2); prev=d[:-1,:B]; new=torch.zeros_like(live); new[7::8]=True      # the first look of every new movement; the one held before is left out on both sides
    ok=F5!=prev[...,None]; hit=F5==d[1:,:B,None]; go=(hit&ok).any(2)&live&same&new&by[1:]; a=(A*m.sure.clamp(max=4.6).exp()).masked_fill(~ok,-1e4)[go]; t=hit[go].long().argmax(1)
    return F.cross_entropy(a,t),torch.stack([(a.argmax(1)==t).float().mean(),(1/ok[go].sum(1).float()).mean()])
if __name__=='__main__': main()
