"""Z: how fine a sense of time does each pace ask for? `clock`: one that knows this life's ripening time but whose inner clock errs by w (sd as a share of the time, fresh each meal) and waits b longer (best b taken): its score. `CHECKPOINT`: the infant's two halves (did not touch in the last second before / touched in the first second after), and when it first touches, as a share of the ripening time.   python precise.py clock | CHECKPOINT [SHEET] [wipe]"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, sflock as F, infant2 as I
torch.set_num_threads(3); K=I.K; NET='gru' if '-gru' in sys.argv[1] else 'hebb'; P=dict(uneven=(None,80),one=(1.,64),two=(.5,128),four=(.25,256)); f=sys.argv[1]; n=700 if f!='clock' else 1500
SEED=int(sys.argv[2]) if len(sys.argv)>2 else 3; WIPE=len(sys.argv)>3
def run(pace,L,act,seed=None):
    seed=SEED if seed is None else seed
    g=torch.Generator().manual_seed(seed); I.Base.floor=.2; W=I.WORLDS['Z'](n,g,True); i=torch.arange(n); W.s2=0; first=torch.full((n,),-1.); rec=[]; B=[0,0]; A=[0,0]; hit=tot=0.
    for t in range(L):
        W.dt=torch.exp(torch.rand(n,generator=g)*2.0794-1.3863) if pace is None else torch.full((n,),pace); W.sense(); a=act(W,t); T=a==W.food; new=(first<0)&T; first=torch.where(new,W.since/W.tau,first); since=W.since.clone(); bt,ft=W.bt.clone(),W.ft.clone(); before=~W.ripe&(since>=W.tau-1-W.eps); after=W.ripe&(since<W.tau+1-W.eps); ate=T&W.ripe
        fb=~(bt|(before&T)); fa=ft|(after&T); _,_,ok,pr,_=W.step(a); hit+=float((ok*pr).sum()); tot+=float(pr.sum()); B[0]+=int((fb&pr).sum()); A[0]+=int((fa&pr).sum())
        if t*(pace or .85)>24: rec.append(first[ate&(first>=0)])
        first=torch.where(ate,-1.,first)
    I.Base.floor=0.; q=torch.cat(rec); return hit/tot,B[0]/tot,A[0]/tot,q
if f=='clock':
    for w in (0.,.05,.1,.15):
        out=[]
        for q,(pace,L) in P.items():
            best=(0,0)
            for b in (-.08,-.05,-.02,0.,.03,.07):
                gg=torch.Generator().manual_seed(9); st=dict(e=torch.randn(n,generator=gg)*w)
                def act(W,t):
                    if t: st['e']=torch.where(W.since<=W.dt_last+1e-3,torch.randn(n,generator=gg)*w,st['e'])
                    W.dt_last=W.dt; return torch.where(W.since>=W.tau*(1+b+st['e'])-1e-3,W.food,K)
                s=run(pace,L,act)[0]; best=max(best,(round(s,2),b))
            out.append(f'{q} {best[0]:.2f} (waits {best[1]:.2f} longer)')
        print(f'inner clock errs by {w:.2f}:',' | '.join(out),flush=True)
else:
    p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True).items() if k!='eye'}; eye=torch.eye(I.A); i=torch.arange(n); print(f,'sheet',SEED,'memory wiped each look' if WIPE else '')
    for q,(pace,L) in P.items():
        st=dict(h=torch.zeros(1,n,F.HID[NET]),felt=torch.zeros(n,I.D+2*I.A+1),d=torch.ones(n),look=None)
        def act(W,t):
            V=lambda x:x.view(1,1,n,*x.shape[1:]); st['look']=W.look; st['h'],lg,_,_=F.fwd(NET,p,V(W.look),V(torch.stack([W.store,W.lamp],1)),V(st['felt']),V(W.sound),st['h']*(0. if WIPE else 1.),st['d'].view(1,1,n)); a=lg.view(n,I.A).argmax(1); d=W.dt.clone(); st['d']=d; s0=W.step
            def step(a_): r=s0(a_); W.step=s0; st['felt']=torch.cat([torch.nn.functional.pad(st['look'],(0,0,0,1))[i,r[1]],eye[r[1]],eye[a_],(r[0]/(d if FELT else 1.))[:,None]*10],1); return r
            W.step=step; return a
        FELT=True
        s,b,a_,x=run(pace,L,act); y=x.sort().values; Q=lambda z: float(y[int(z*(len(y)-1))]); er=(x-1).abs().median(); print(f'  {q:6s} score {s:.2f} | kept off before {b:.2f}, touched after {a_:.2f} | first touch at {Q(.1):.2f} {Q(.25):.2f} {Q(.5):.2f} {Q(.75):.2f} {Q(.9):.2f} of the ripening time (10 25 50 75 90%) | typical error {float(er):.3f}',flush=True)

if f=='clock':
    for h in (6.,8.,9.5,11.,13.): print(f'always waits {h} s, whatever the life: typical error',' '.join(f"{q} {float((run(pace,L,lambda W,t: torch.where(W.since>=h-1e-3,W.food,K))[3]-1).abs().median()):.2f}" for q,(pace,L) in P.items()),flush=True)
