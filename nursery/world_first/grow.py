"""python go.py grow NAME BIRTH FROM STRETCHES      a new body at every stay (bodies.py).  Learns over stretches of 80 looks (10.7 s), so that trying and knowing can meet inside one.  64 lives in answering worlds, 16 go on with real scenes.  Nothing is emptied; what teaches is foresight, and with MINE or STROKES also the question which of its own movements made a change, nearly the question of the exam (12-28: this line used to say that only foresight teaches)."""
import os, sys, pickle, time, threading, queue
def whose5(m,X,last,dev='cuda',change=False):
    """two outcomes of two movements from one moment: which belongs to which?  chance .50; the names of the movements were drawn anew for this stay, so with nothing behind it nobody can know"""
    import torch, numpy as np, torch.nn.functional as F
    was=m.training; m.eval(); ok=[]
    with torch.no_grad():
        for b in range(0,len(X),50):
            o=X[b:b+50]; t=lambda f:torch.from_numpy(np.stack([f(x) for x in o])).to(dev); e,a,d=t(lambda x:x[0][-last:]).transpose(0,1),t(lambda x:x[1][-last:]).transpose(0,1),t(lambda x:x[2][-last:]).transpose(0,1).long(); x,y=[torch.tensor([z[i] for z in o],device=dev) for i in (3,4)]
            with torch.autocast('cuda',torch.bfloat16):
                v,w=[torch.cat(z) for z in zip(*[m.sense(e[k:k+10],a[k:k+10],e[k-1] if k else None) for k in range(0,last,10)])]; h,_=m.live(v,w,m.fresh(len(o),dev),did=d); mem=(m.lay(m.start(len(o),dev),h,v,d,*((w,) if getattr(m,'whole',0) else ())),) if hasattr(m,'lay') else (); h=h[-1]; z=[m.about(h,k,*mem).float() for k in (x,y)]; f=[m.sense(t(lambda x:x[i])[None],a[-1:],e[-1])[0][0].float() for i in (5,6)]; q=[m.coming(k) if change else m.ahead(k,0) for k in z]; p=[m.came(k-v[-1].float()) if change else F.normalize(m.is_eye(k).float(),dim=-1) for k in f]
            g=((q[0]-q[1])*(p[0]-p[1])).sum(1); ok.append((g>0).float()+.5*(g==0).float())
    m.train(was); return float(torch.cat(ok).mean())
def main():
    import numpy as np, torch, torch.nn as nn, bodies; from hands import Handed; from live import Store, wander, draw, exam, guess, checkpoint, ThreadPoolExecutor, D, DEV
    NAME,BIRTH,FROM,CH=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]); T=80; P=int(os.environ.get('LIVES',64)); C=P//4; say=lambda *x:print(time.strftime('%H:%M:%S'),*x,flush=True); QUICK=CH<500
    torch.manual_seed(BIRTH); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.benchmark=True; MEM=os.environ.get('MEMORY')
    CHG=os.environ.get('CHANGE'); ME=os.environ.get('MINE')
    if ME: from change import mine_fair
    GA=os.environ.get('GAUGE'); G_=[]; RE=os.environ.get('RETINA'); ARM=os.environ.get('ARM')
    TOD=os.environ.get('TODDLER'); FE_=[]
    if RE: from retina import seen, scene, where; seen={'1':seen,'2':scene,'3':where}[RE]
    if GA: from change import gauge
    STK=os.environ.get('STROKES')
    if STK: from strokes import Strokes, lessons, wants; m=Strokes().to(DEV); XW=pickle.load(open(D+'out/want_5.pkl','rb'))[:300 if not QUICK else 50]
    PL=os.environ.get('PLACES')
    if PL: import placed; m=placed.Placed().to(DEV)
    if STK: pass
    elif TOD: from feeling import Feeling,feels; m=Feeling().to(DEV)
    elif os.environ.get('RETINA'): from retina import Retina,Where; m=(Where if os.environ['RETINA']=='3' else Retina)().to(DEV)
    elif os.environ.get('CERE'): from cere import Cere; m=Cere().to(DEV)
    elif os.environ.get('AGAIN'): from again import Again; m=Again().to(DEV)
    elif CHG: from change import ChHanded,ChRecalling; m=(ChRecalling if MEM else ChHanded)().to(DEV)
    elif MEM: from recall import Recalling; m=Recalling().to(DEV)
    else: m=Handed().to(DEV)
    if FROM!='blank' and STK: torch.manual_seed(BIRTH)
    if FROM!='blank': g=m.load_state_dict(torch.load(f'{D}out/{FROM}.pt',weights_only=True),strict=not(MEM or CHG)); say('newly born parts',g.missing_keys)
    if FROM!='blank' and STK and any(k[:3]=='far' for k in g.missing_keys): [f.load_state_dict(m.alter.state_dict()) for f in m.far]
    mem=m.start(P+C,DEV) if MEM else None
    X,Y=pickle.load(open(D+('out/toddlers.pkl' if TOD else 'out/arms.pkl' if ARM else 'out/bodies.pkl'),'rb')); X,Y=X[:600 if not QUICK else 100],Y[:300 if not QUICK else 50]; WE,WA=np.load(D+'data/watch_eye.npy'),np.load(D+'data/watch_ear.npy'); S=Store(); r=np.random.default_rng(BIRTH); q=queue.Queue(3)
    read=lambda: say('   my hand in worlds never lived, after 4 30 120 240 looks:',' '.join(f'{whose5(m,X,k):.3f}' for k in (4,30,120,240)),'| lived',' '.join(f'{whose5(m,Y,k):.3f}' for k in (4,240)),*(['|| by the change it foresees:',' '.join(f'{whose5(m,X,k,change=True):.3f}' for k in (4,30,120,240)),'| lived',' '.join(f'{whose5(m,Y,k,change=True):.3f}' for k in (4,240))] if CHG else []),*([f'|| a wanted moment 8 / 16 looks off, of five: {wants(m,XW,240,8):.3f} / {wants(m,XW,240,16):.3f}, after 4 looks {wants(m,XW,4,16):.3f}'] if STK else []),*([f'|| place by place: whose doing after 4 30 240 looks',' '.join(f'{placed.whose(m,X,k):.3f}' for k in (4,30,240)),f'| wanted, four / sixteen looks off {placed.wants(m,XW,240,4,1):.3f} / {placed.wants(m,XW,240,16,2):.3f}'] if PL else []))
    def bring():
        many=__import__('toddler').ManyToddlers(P,BIRTH) if TOD else __import__('arm').ManyArms(P,BIRTH) if ARM else bodies.ManyBodies(P,bodies.lived(),BIRTH)
        with ThreadPoolExecutor(2) as ex:
            while True:
                j=r.integers(0,len(S.where),C); f=ex.map(lambda x:S.clip(S.where[x]),j); e,a,d0,w0,five=many.stretch(T); o=list(f); d=np.full((T,P+C),18); w=np.full((T,P+C),18); d[:,:P],w[:,:P]=d0,w0
                q.put([torch.from_numpy(x).pin_memory() for x in (e,a,d,w,np.stack([x[0] for x in o],1),np.stack([x[1] for x in o]).reshape(C,80,10,64).swapaxes(0,1).copy(),five)])
    threading.Thread(target=bring,daemon=True).start()
    waited=[0.]
    def take(): t_=time.time(); o_=q.get(); waited[0]+=time.time()-t_; return o_
    opt=torch.optim.AdamW([{'params':[p for n,p in m.named_parameters() if p.ndim>1 and n[:3] not in('did','act') and n[:4]!='will'],'weight_decay':.02},{'params':[p for n,p in m.named_parameters() if not(p.ndim>1 and n[:3] not in('did','act') and n[:4]!='will')],'weight_decay':0}],lr=1,betas=(.9,.98)); h=m.fresh(P+C,DEV); was=None; L=[]; say('START',sys.argv); read(); t0=time.time()
    for u in range(CH):
        lr=3e-4*min(1,(u+1)/300)*(1 if u<.6*CH else .02+.98*(.5+.5*np.cos(np.pi*(u/CH-.6)/.4))); [x.update(lr=lr) for x in opt.param_groups]; e,a,d,w,se,sa,five=[y.to(DEV,non_blocking=True) for y in take()]
        se,sa=wander(se,sa,(0,)+draw(C)); e=torch.cat([e.float(),se],1); a=torch.cat([a.float(),torch.cat([sa.float(),torch.cat([sa.new_full((*sa.shape[:-1],32),128).float(),sa.new_zeros((*sa.shape[:-1],32)).float()],-1)],-1) if TOD else sa],1); z=torch.rand(P+C,device=DEV); shut=(z<.05).expand(T,-1); deaf=((z>=.05)&(z<.25)).expand(T,-1); p=10
        with torch.autocast('cuda',torch.bfloat16): v,b,*pf=[torch.cat(x) for x in zip(*[checkpoint(m.sense,e[t:t+p],a[t:t+p],e[t-1] if t else was,*([True] if PL else []),use_reentrant=False) for t in range(0,T,p)])]; y,h2=m.live(v,b,h,shut,deaf,d); tr=m.lay(mem,y,v*(~shut)[...,None],d,*((torch.cat([b[...,:m.o]*(~deaf)[...,None],b[...,m.o:]],-1),) if getattr(m,'whole',0) else ())) if MEM else None; y0=y; y=m.about(y,w,tr) if MEM else m.about(y,w)
        l,hit=guess(m,y.float(),v.float(),b.float()); cl,ch=m.lesson(y.float(),v.float()) if CHG and not STK else (l.new_zeros(()),l.new_zeros(())); me=l.new_zeros(2)
        if STK:
            with torch.autocast('cuda',torch.bfloat16):
                give=[]; cl,me=lessons(m,y0,v,d,w,five.long(),tr,give=give)
                if PL: c2,m2=placed.lessons(m,y0,e,pf[0],d,five.long(),*give); cl=cl+c2; me=torch.cat([m2,me])
        elif ME:
            with torch.autocast('cuda',torch.bfloat16): ml,me=mine_fair(m,y0,v,d,five.long(),tr)
            cl=cl+ml
        if RE:
            nw=torch.zeros(T-1,P+C,dtype=torch.bool,device=DEV); nw[:,:P]=(five[1:]!=five[:-1]).any(2)
            with torch.autocast('cuda',torch.bfloat16): rl,rg=seen(m,y,e,nw,P)
            cl=cl+rl; G_.append(rg)
            if (u+1)%(10 if QUICK else 100)==0: say('   of the change in the dots, foreseen: arm %.3f, scenes %.3f'%tuple(torch.stack(G_).mean(0).tolist())); G_.clear()
        if TOD:
            with torch.autocast('cuda',torch.bfloat16): fl,fg=feels(m,y,a,d,w,nw,P)
            cl=cl+fl; FE_.append(fg)
            if (u+1)%(10 if QUICK else 100)==0: x=torch.stack(FE_).mean(0).tolist(); FE_.clear(); say('   of its own body, foreseen 1 4 8 looks on: joints',' '.join(f'{q:.2f}' for q in x[0:9:3]),'| turning',' '.join(f'{q:.2f}' for q in x[1:9:3]),'| skin',' '.join(f'{q:.2f}' for q in x[2:9:3]),'|| at the beginning of a movement: joints',' '.join(f'{q:.2f}' for q in x[9::3]),'| skin',' '.join(f'{q:.2f}' for q in x[11::3]))
        if GA:
            nw=torch.zeros(T-1,P+C,dtype=torch.bool,device=DEV); nw[:,:P]=(five[1:]!=five[:-1]).any(2); gl,gx=gauge(m,y,v,nw); cl=cl+gl; G_.append(gx)
            if (u+1)%100==0: say('   of all that changed, foreseen with its size: %.3f'%torch.stack(G_).mean()); G_.clear()
        opt.zero_grad(set_to_none=True); (l.mean()+cl).backward(); n=nn.utils.clip_grad_norm_(m.parameters(),1.)
        if torch.isfinite(n): opt.step(); h=h2.detach().float(); mem=m.keep(tr) if MEM else None
        else: say('a broken push thrown away'); h=m.fresh(P+C,DEV)
        was=e[-1].detach(); L.append(torch.cat([l.detach(),hit,ch.detach()[None],me.detach()]))
        if (u+1)%(10 if QUICK else 100)==0: x=torch.stack(L).mean(0).tolist(); L=[]; say(f'{u+1}/{CH} {(u+1)/(time.time()-t0):.2f}/s (waiting for the worlds {waited[0]/(time.time()-t0):.0%}) | next of 768',' '.join(f'{x[6+2*i]:.2f}/{x[7+2*i]:.2f}' for i in range(3)),'| of 80 own',' '.join(f'{x[12+2*i]:.2f}/{x[13+2*i]:.2f}' for i in range(3)),f'| off {sum(x[:6])/6:.2f} | which change next, '+(f'which change, which movement (blind .30), strokes 1 4 8: {x[-6]:.2f} {x[-5]:.3f}, {x[-4]:.2f} {x[-3]:.3f}, {x[-2]:.2f} {x[-1]:.3f}' +(f' | place by place, strokes 1 4 16: {x[-12]:.2f} {x[-11]:.3f}, {x[-10]:.2f} {x[-9]:.3f}, {x[-8]:.2f} {x[-7]:.3f}' if PL else '') if STK else f'of 79: {x[-3]:.3f} | which movement of mine: {x[-2]:.3f} (blind {x[-1]:.3f})')+f' | GB {torch.cuda.max_memory_allocated()/1e9:.1f}')
        if (u+1)%(50 if QUICK else 500)==0 or u+1==CH: say('   trust in its pages',m.trust.tolist()) if hasattr(m,'trust') else None; read(); torch.save(m.state_dict(),f'{D}out/{NAME}.pt')
    say('real scenes never lived: own sound %.3f backwards %.3f strange %.3f'%exam(m,WE,WA)); say('END'); os._exit(0)
