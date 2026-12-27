"""Step two: the same mind gets a hand.  Two in three lives go through answering worlds (worlds.py), one in three goes on with the real clips, so that what was seen is not lost.  Nothing is emptied between worlds.  It still learns only by foreseeing, now also from what its own hand is about to do.
The hand moves by itself, as an infant's does before it has reasons: an act drawn anew now and then (held 1 to 16 looks, long holds rarer), some lives restless, some still.  Given by the designer, paid by nothing, and to go when it has reasons of its own (step three).
python hands.py NAME BIRTH FROM|blank CHUNKS"""
import sys, time, threading, queue, numpy as np, torch, torch.nn as nn; from brain import *
class Handed(Mind):
    def __init__(s,H=1024,o=512): super().__init__(H,o); s.did=nn.Embedding(19,2*o); s.will=nn.Embedding(19,H); nn.init.zeros_(s.did.weight); nn.init.zeros_(s.will.weight)      # 18: no hand (the clips)
    def live(s,v,a,h,shut=None,deaf=None,did=None):
        if shut is not None: v=v*(~shut)[...,None]
        if deaf is not None: a=a*(~deaf)[...,None]
        x=torch.cat([v,a],2); x=x if did is None else x+s.did(did); x,l=s.low(x,h[:1]); y,u=s.high(s.mid(x),h[1:]); return s.norm(x+y),torch.cat([l,u])
class Hand:
    def __init__(s,n,seed): s.g=np.random.default_rng(seed); s.n=n; s.a=np.zeros(n,int); s.left=np.zeros(n,int); s.rest=s.g.random(n)*.6
    def next(s): new=s.left<=0; k=new.sum(); s.a[new]=np.where(s.g.random(k)<s.rest[new],0,s.g.integers(0,18,k)); s.left[new]=np.exp(s.g.random(k)*np.log(17)).astype(int); s.left-=1; return s.a.copy()
if __name__=='__main__':
    import worlds; NAME,BIRTH,FROM,CH=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]); D='D:/ATANOR-experiments/world-first/'; DEV='cuda'; T=40; P,C=64,32; KEPT=1600
    torch.manual_seed(BIRTH); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.benchmark=True; m=Handed().to(DEV)
    if FROM!='blank': print(m.load_state_dict(torch.load(f'{D}out/{FROM}.pt',weights_only=True),strict=False),flush=True)
    EY,EA=np.load(D+'data/eye.npy',mmap_mode='r'),np.load(D+'data/ear.npy',mmap_mode='r'); N=len(open(D+'data/names.txt').read().split('\n'))-KEPT
    q=queue.Queue(6)
    def bring():
        many=worlds.Many(P,worlds.lived(),BIRTH); hand=Hand(P,BIRTH); r=np.random.default_rng(BIRTH); did=np.zeros(P,int)
        while True:
            i=r.integers(0,N,C); ce=np.stack([EY[x] for x in i]); ca=np.stack([EA[x] for x in i]).reshape(C,80,10,64)
            for c in (0,1):
                e=np.empty((T,P+C,64,64,3),np.uint8); a=np.empty((T,P+C,10,64),np.uint8); w=np.full((T,P+C),18); d=np.full((T,P+C),18); e[:,P:]=ce[:,c*T:c*T+T].swapaxes(0,1); a[:,P:]=ca[:,c*T:c*T+T].swapaxes(0,1)
                for t in range(T): e[t,:P],a[t,:P],_,_=many.step(did); d[t,:P]=did; did=hand.next(); w[t,:P]=did      # what came of the last act; then what the hand does next
                q.put([torch.from_numpy(x).pin_memory() for x in (e,a,d,w)])
    threading.Thread(target=bring,daemon=True).start(); say=lambda *x:print(time.strftime('%H:%M:%S'),*x,flush=True)
    opt=torch.optim.AdamW([{'params':[p for p in m.parameters() if p.ndim>1],'weight_decay':.02},{'params':[p for p in m.parameters() if p.ndim<2],'weight_decay':0}],lr=1,betas=(.9,.98)); h=m.fresh(P+C,DEV); was=None; t0=time.time(); L=[]; say('START',sys.argv)
    for u in range(CH):
        lr=3e-4*min(1,(u+1)/500)*(1 if u<.6*CH else .5+.5*np.cos(np.pi*(u/CH-.6)/.4)); [x.update(lr=lr) for x in opt.param_groups]; e,a,d,w=[x.to(DEV,non_blocking=True) for x in q.get()]
        z=torch.rand(P+C,device=DEV); shut=(z<.1).expand(T,-1); deaf=((z>=.1)&(z<.2)).expand(T,-1)
        with torch.autocast('cuda',torch.bfloat16): v,b=m.sense(e,a,was); y,h2=m.live(v,b,h,shut,deaf,d); y=y+m.will(w)
        l,hit=guess(m,y.float(),v.float(),b.float(),None); opt.zero_grad(set_to_none=True); l.mean().backward(); n=nn.utils.clip_grad_norm_(m.parameters(),1.)
        if torch.isfinite(n): opt.step(); h=h2.detach().float()
        else: say('a broken push thrown away'); h=m.fresh(P+C,DEV)
        was=e[-1]; L.append(torch.cat([l.detach(),hit]))
        if (u+1)%200==0 or u+1==CH: x=torch.stack(L).mean(0).tolist(); L=[]; say(f'{u+1}/{CH} {(u+1)/(time.time()-t0):.2f}/s | picked right of 768, sight/sound:',' '.join(f'{k/8:g}s {x[6+2*i]:.2f}/{x[7+2*i]:.2f}' for i,k in enumerate(AHEAD)),f'| off {sum(x[:6])/6:.2f}')
        if (u+1)%2000==0 or u+1==CH: torch.save(m.state_dict(),f'{D}out/{NAME}.pt')
    say('END')
