"""python rear.py NAME BIRTH PASSES [LIVES]     the mind lives through the clips one after another (the last 1600 are kept for exams); nothing is emptied between scenes and nothing says that one ended.  Every 40 looks (5 s) it learns from how it foresaw."""
import sys, time, threading, queue, numpy as np, torch, torch.nn as nn; from brain import *
NAME,BIRTH,PASSES=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); B=int(sys.argv[4]) if len(sys.argv)>4 else 96; D='D:/ATANOR-experiments/world-first/'; DEV='cuda'; T=40; KEPT=1600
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
threading.Thread(target=bring,daemon=True).start()
opt=torch.optim.AdamW([{'params':[p for p in m.parameters() if p.ndim>1],'weight_decay':.02},{'params':[p for p in m.parameters() if p.ndim<2],'weight_decay':0}],lr=1,betas=(.9,.98)); say=lambda *x:print(time.strftime('%H:%M:%S'),*x,flush=True)
say('START',sys.argv,'weights',sum(p.numel() for p in m.parameters()),'clips lived',N,'steps',2*STEPS); h=m.fresh(B,DEV); was=None; t0=time.time(); L=[]
for s in range(STEPS):
    e,a=[x.to(DEV,non_blocking=True) for x in q.get()]; e=e.transpose(0,1); a=a.view(B,80,10,64).transpose(0,1)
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
    if (s+1)%1000==0 or s+1==STEPS: torch.save(m.state_dict(),f'{D}out/{NAME}.pt')
say('END')
