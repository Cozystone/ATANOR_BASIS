"""Step two: the same mind gets a hand.  Two lives in three go through answering worlds (worlds.py), one in three lives on in real scenes, so that what was seen is not lost.  Nothing is emptied between worlds.  It learns only by foreseeing, now also from what its hand is about to do.
The hand moves by itself, as an infant's does before it has reasons: an act drawn anew now and then (held 1 to 16 looks, long holds rarer), some lives restless, some still.  Given by the designer, paid by nothing, to go when it has reasons of its own (step three).
python hands.py NAME BIRTH FROM|blank STEPS"""
import os, sys, pickle, time, threading, queue, numpy as np, torch, torch.nn as nn, torch.nn.functional as F; from brain import *
class Handed(Mind):
    def __init__(s,H=int(__import__("os").environ.get("SIZE",1024)),o=512): super().__init__(H,o); s.did=nn.Embedding(19,2*o); s.will=nn.Sequential(nn.Embedding(19,64),nn.Linear(64,2*H)); nn.init.zeros_(s.did.weight); nn.init.zeros_(s.will[1].weight); nn.init.zeros_(s.will[1].bias)      # 18: no hand (the scenes)
    def live(s,v,a,h,shut=None,deaf=None,did=None):
        if shut is not None: v=v*(~shut)[...,None]
        if deaf is not None: a=a*(~deaf)[...,None]
        x=torch.cat([v,a],2); x=x if did is None else x+s.did(did); x,l=s.low(x,h[:1]); y,u=s.high(s.mid(x),h[1:]); return s.norm(x+y),torch.cat([l,u])
    def about(s,y,w): g,b=s.will(w).chunk(2,-1); return y*(1+g)+b      # what I am about to do bends what I foresee
class Hand:
    def __init__(s,n,seed): s.g=np.random.default_rng(seed); s.n=n; s.a=np.zeros(n,int); s.left=np.zeros(n,int); s.rest=s.g.random(n)*.6
    def next(s): new=s.left<=0; k=new.sum(); s.a[new]=np.where(s.g.random(k)<s.rest[new],0,s.g.integers(0,18,k)); s.left[new]=np.exp(s.g.random(k)*np.log(17)).astype(int); s.left-=1; return s.a.copy()
@torch.no_grad()
def whose(m,X,last=120,dev='cuda'):
    """two outcomes of two acts from one moment: does it say which outcome belongs to which act?  chance .50.  last: how many looks of this stay it has behind it; 120 against 4 shows what it found out during the stay itself"""
    was=m.training; m.eval(); ok=[]
    for b in range(0,len(X),50):
        o=X[b:b+50]; t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).to(dev); e,a,d=t(0).transpose(0,1)[-last:],t(1).transpose(0,1)[-last:],t(2).transpose(0,1)[-last:]; x,y=[torch.tensor([int(z[i]) for z in o],device=dev) for i in (3,4)]
        with torch.autocast('cuda',torch.bfloat16):
            v,w=[torch.cat(z) for z in zip(*[m.sense(e[k:k+10],a[k:k+10],e[k-1] if k else None) for k in range(0,last,10)])]; h,_=m.live(v,w,m.fresh(len(o),dev),did=d); h=h[-1]; q=[m.ahead(m.about(h,k).float(),0) for k in (x,y)]; p=[F.normalize(m.is_eye(m.sense(t(i)[None],a[-1:],e[-1])[0][0]).float(),dim=-1) for i in (5,6)]
        g=((q[0]-q[1])*(p[0]-p[1])).sum(1); ok.append((g>0).float()+.5*(g==0).float())
    m.train(was); return float(torch.cat(ok).mean())
if __name__=='__main__':
    import worlds; from live import *; NAME,BIRTH,FROM,CH=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]); T=40; P,C=64,32; say=lambda *x:print(time.strftime('%H:%M:%S'),*x,flush=True)
    torch.manual_seed(BIRTH); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.benchmark=True; m=Handed().to(DEV)
    if FROM!='blank': say(m.load_state_dict(torch.load(f'{D}out/{FROM}.pt',weights_only=True),strict=False).missing_keys)
    FK=D+f'out/forked_{"full" if CH>1000 else "small"}.pkl'
    if not os.path.exists(FK): x=(worlds.forked(worlds.KEPT,77,400 if CH>1000 else 50),worlds.forked(worlds.lived(),78,400 if CH>1000 else 50)); pickle.dump(x,open(FK+'.part','wb')); os.replace(FK+'.part',FK)
    XK,XL=pickle.load(open(FK,'rb')); say('forked moments: worlds never lived',len(XK),'lived',len(XL)); WE,WA=np.load(D+'data/watch_eye.npy'),np.load(D+'data/watch_ear.npy'); S=Store(); r=np.random.default_rng(BIRTH); q=queue.Queue(4); q2=queue.Queue(8)
    def scenes():
        n=0
        with ThreadPoolExecutor(4) as ex:
            while True:
                if n%50==0: S.more()
                n+=1; j=r.integers(0,len(S.where),C); o=list(ex.map(lambda x:S.clip(S.where[x]),j)); e,a=np.stack([x[0] for x in o],1),np.stack([x[1] for x in o]).reshape(C,80,10,64).swapaxes(0,1).copy()
                for c in (0,1): q2.put((c,e[c*T:c*T+T],a[c*T:c*T+T]))
    def played():
        many=worlds.Many(P,worlds.lived(),BIRTH)
        while True:
            e,a,d0,w0=many.stretch(T); d=np.full((T,P+C),18); w=np.full((T,P+C),18); d[:,:P],w[:,:P]=d0,w0      # what came of the last act; then what the hand does next
            c,se,sa=q2.get(); q.put([c]+[torch.from_numpy(x).pin_memory() for x in (e,a,d,w,se,sa)])
    for f in (scenes,played): threading.Thread(target=f,daemon=True).start()
    new=[p for n,p in m.named_parameters() if n[:3]=='did' or n[:4]=='will']; ids={id(p) for p in new}; old=[p for p in m.parameters() if id(p) not in ids]
    opt=torch.optim.AdamW([{'params':[p for p in old if p.ndim>1],'weight_decay':.02},{'params':[p for p in old if p.ndim<2]+new,'weight_decay':0}],lr=1,betas=(.9,.98)); h=m.fresh(P+C,DEV); was=None; t0=time.time(); L=[]; say('START',sys.argv); d_=None; say('   before: whose doing, never lived %.3f lived %.3f'%(whose(m,XK),whose(m,XL)))
    for u in range(CH):
        lr=3e-4*min(1,(u+1)/500)*(1 if u<.6*CH else .02+.98*(.5+.5*np.cos(np.pi*(u/CH-.6)/.4))); [x.update(lr=lr) for x in opt.param_groups]; c,*x=q.get(); e,a,d,w,se,sa=[y.to(DEV,non_blocking=True) for y in x]
        if c==0 or d_ is None: d_=draw(C); z=torch.rand(P+C,device=DEV)
        se,sa=wander(se,sa,(c*T,)+d_); e=torch.cat([e.float(),se],1); a=torch.cat([a.float(),sa],1); shut=(z<.1).expand(T,-1); deaf=((z>=.1)&(z<.3)).expand(T,-1); p=T//4
        with torch.autocast('cuda',torch.bfloat16): v,b=[torch.cat(x) for x in zip(*[checkpoint(m.sense,e[t:t+p],a[t:t+p],e[t-1] if t else was,use_reentrant=False) for t in range(0,T,p)])]; y,h2=m.live(v,b,h,shut,deaf,d); y=m.about(y,w)
        l,hit=guess(m,y.float(),v.float(),b.float()); opt.zero_grad(set_to_none=True); l.mean().backward(); n=nn.utils.clip_grad_norm_(m.parameters(),1.)
        if torch.isfinite(n): opt.step(); h=h2.detach().float()
        else: say('a broken push thrown away'); h=m.fresh(P+C,DEV)
        was=e[-1].detach(); L.append(torch.cat([l.detach(),hit]))
        if (u+1)%(200 if CH>1000 else 20)==0: x=torch.stack(L).mean(0).tolist(); L=[]; say(f'{u+1}/{CH} {(u+1)/(time.time()-t0):.2f}/s | next of 768',' '.join(f'{x[6+2*i]:.2f}/{x[7+2*i]:.2f}' for i in range(3)),'| of 40 own',' '.join(f'{x[12+2*i]:.2f}/{x[13+2*i]:.2f}' for i in range(3)),f'| off {sum(x[:6])/6:.2f} | GB {torch.cuda.max_memory_allocated()/1e9:.1f}')
        if (u+1)%(1000 if CH>1000 else 40)==0 or u+1==CH: say('   whose doing, worlds never lived %.3f (after 4 looks only %.3f), lived %.3f (%.3f) |'%(whose(m,XK),whose(m,XK,4),whose(m,XL),whose(m,XL,4)),'scenes: own sound %.3f backwards %.3f strange %.3f'%exam(m,WE,WA)); torch.save(m.state_dict(),f'{D}out/{NAME}.pt')
    say('END'); os._exit(0)      # the worlds close with it
