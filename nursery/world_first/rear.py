"""python rear.py NAME BIRTH PASSES [LIVES]     the mind lives through the clips one after another (the last 1600 are kept for exams); nothing is emptied between scenes and nothing says that one ended.  Every 40 looks (5 s) it learns from how it foresaw."""
import sys, time, threading, queue, numpy as np, torch, torch.nn as nn; from brain import *
NAME,BIRTH,PASSES=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); B=int(sys.argv[4]) if len(sys.argv)>4 else 96; D='D:/ATANOR-experiments/world-first/'; DEV='cuda'; T=40; KEPT=2000      # the last 1600 for the exams, 400 before them to watch by the way whether it carries over
torch.manual_seed(BIRTH); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.benchmark=True; m=Mind().to(DEV); torch.save(m.state_dict(),f'{D}out/{NAME}_blank.pt')
EY,EA=np.load(D+'data/eye.npy',mmap_mode='r'),np.load(D+'data/ear.npy',mmap_mode='r'); K=len(open(D+'data/names.txt').read().split('\n')); N=K-KEPT; r=np.random.default_rng(BIRTH); STEPS=int(PASSES*N/B)
q=queue.Queue(6)
def bring():
    left=np.array([],int)
    for _ in range(STEPS):
        if len(left)<B: left=np.concatenate([left,r.permutation(N)])
        i,left=left[:B],left[B:]; o=np.argsort(i); e=np.empty((B,80,64,64,3),np.uint8); a=np.empty((B,800,64),np.uint8)
        for x in o: e[x]=EY[i[x]]; a[x]=EA[i[x]]
        q.put((torch.from_numpy(e).pin_memory(),torch.from_numpy(a).pin_memory()))
def wander(e,a):
    """no scene comes twice in the same way: the eye stands nearer or farther and drifts, left and right may be swapped (a mirror), light and loudness and pitch differ a little.  One draw holds for a whole scene.  e B 80 64 64 3, a B 800 64"""
    n=len(e); u=lambda *z:torch.rand(*z,device=DEV); k=(.55+.45*u(n))[:,None]; w=torch.linspace(0,1,80,device=DEV)[None]; at=lambda: ((2*u(n,1)-1)*(1-w)+(2*u(n,1)-1)*w)*(1-k); m_=torch.where(u(n,1)<.5,-1.,1.); o=torch.zeros(n,80,device=DEV)
    th=torch.stack([torch.stack([k*m_+o,o,at()],2),torch.stack([o,k+o,at()],2)],2).flatten(0,1); x=e.flatten(0,1).permute(0,3,1,2).float(); x=nn.functional.grid_sample(x,nn.functional.affine_grid(th,x.shape,align_corners=False),padding_mode='border',align_corners=False).permute(0,2,3,1).view(n,80,64,64,3)
    x=((x-128)*(.7+.6*u(n,1,1,1,1))+128+40*(u(n,1,1,1,1)-.5))*(.85+.3*u(n,1,1,1,3)); s=torch.randint(-3,4,(n,1,1),device=DEV); ix=(torch.arange(64,device=DEV)[None,None]+s).clamp(0,63).expand(n,800,64); b=a.float().gather(2,ix)+40*(u(n,1,1)-.5)
    return x.clamp(0,255),b.clamp(0,255)
def watch():
    m.eval(); o=[]
    with torch.no_grad():
        for b in range(4):
            i=range(N+100*b,N+100*b+100); e=torch.from_numpy(np.stack([EY[j] for j in i])).to(DEV).transpose(0,1)[:T]; a=torch.from_numpy(np.stack([EA[j] for j in i])).to(DEV).view(100,80,10,64).transpose(0,1)[:T]
            for deaf in (False,True):
                with torch.autocast('cuda',torch.bfloat16): v,w=m.sense(e,a); y,_=m.live(v,w,m.fresh(100,DEV),None,torch.full((T,100),deaf,device=DEV))
                o.append(torch.cat([z for z in guess(m,y.float(),v.float(),w.float())]).tolist())
    m.train(); x,d=np.mean(o[::2],0),np.mean(o[1::2],0); say('   scenes never lived: next sight/sound',' '.join(f'{x[6+2*i]:.2f}/{x[7+2*i]:.2f}' for i in range(3)),'| own scene',' '.join(f'{x[12+2*i]:.2f}/{x[13+2*i]:.2f}' for i in range(3)),f'| ears covered, sound {d[7]:.3f} {d[9]:.3f} {d[11]:.3f}')
threading.Thread(target=bring,daemon=True).start()
opt=torch.optim.AdamW([{'params':[p for p in m.parameters() if p.ndim>1],'weight_decay':.02},{'params':[p for p in m.parameters() if p.ndim<2],'weight_decay':0}],lr=1,betas=(.9,.98)); say=lambda *x:print(time.strftime('%H:%M:%S'),*x,flush=True)
say('START',sys.argv,'weights',sum(p.numel() for p in m.parameters()),'clips lived',N,'steps',2*STEPS); h=m.fresh(B,DEV); was=None; t0=time.time(); L=[]
for s in range(STEPS):
    e,a=[x.to(DEV,non_blocking=True) for x in q.get()]; e,a=wander(e,a); e=e.transpose(0,1); a=a.view(B,80,10,64).transpose(0,1)
    for c in (0,1):
        u=2*s+c; lr=4e-4*min(1,(u+1)/500)*(.5+.5*np.cos(np.pi*max(0,u/(2*STEPS)-.3)/.7) if u>.6*STEPS else 1); [x.update(lr=lr) for x in opt.param_groups]; ev,ea=e[c*T:c*T+T],a[c*T:c*T+T]
        z=torch.rand(B,device=DEV) if c==0 else z; shut=(z<.1).expand(T,B); deaf=((z>=.1)&(z<.4)).expand(T,B)      # for a whole scene; three in ten hear nothing of it and must foresee its sound from sight
        with torch.autocast('cuda',torch.bfloat16): v,w=m.sense(ev,ea,was); y,h2=m.live(v,w,h,shut,deaf)
        l,hit=guess(m,y.float(),v.float(),w.float(),None); opt.zero_grad(set_to_none=True); l.mean().backward(); n=nn.utils.clip_grad_norm_(m.parameters(),1.)
        if torch.isfinite(n): opt.step(); h=h2.detach().float()
        else: say('a broken push thrown away'); h=m.fresh(B,DEV)
        was=ev[-1]; L.append(torch.cat([l.detach(),hit]))
    if (s+1)%200==0 or s+1==STEPS:
        x=torch.stack(L).mean(0).tolist(); L=[]; say(f'{s+1}/{STEPS} {(s+1)/(time.time()-t0):.2f} scenes-steps/s | picked right of 768, sight/sound:',' '.join(f'{k/8:g}s {x[6+2*i]:.2f}/{x[7+2*i]:.2f}' for i,k in enumerate(AHEAD)),'| of 40 of its own scene',' '.join(f'{x[12+2*i]:.2f}/{x[13+2*i]:.2f}' for i in range(3)),f'| off {sum(x[:6])/6:.2f}')
    if (s+1)%600==0 or s+1==STEPS: watch()
    if (s+1)%1000==0 or s+1==STEPS: torch.save(m.state_dict(),f'{D}out/{NAME}.pt')
say('END')
