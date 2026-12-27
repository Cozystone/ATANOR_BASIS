"""python live.py NAME BIRTH LAST [LIVES]     living on without a gap.  Scenes come from parts/ (gather.py) and new parts are lived as they land: always the scenes met least so far.  When the gathering has ended, LAST more scene-steps with the learning calmed down, then the end.
Kept apart: the 1600 exam clips, 400 to watch by the way, and every other clip cut from the same films as those."""
import sys, os, time, glob, threading, queue, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2; from torch.utils.checkpoint import checkpoint; from brain import *
from concurrent.futures import ThreadPoolExecutor
D='D:/ATANOR-experiments/world-first/'; DEV='cuda'; cv2.setNumThreads(1)
def kept(): n=open(D+'data/names.txt').read().split('\n'); return n[-2000:-1600],n[-1600:]
class Store:
    def __init__(s): s.p={}; s.where=[]; s.seen=np.zeros(0,np.int32); w,x=kept(); s.shut={n[:11] for n in w+x}; s.name={}; s.more()
    def more(s):
        for f in sorted(glob.glob(D+'parts/*.eye')):
            k=os.path.basename(f)[:-4]
            if k in s.p: continue
            names=open(D+f'parts/{k}.txt').read().split('\n'); s.p[k]=(np.memmap(f,np.uint8,'r'),np.load(D+f'parts/{k}.ix.npy'),np.load(D+f'parts/{k}.ear.npy',mmap_mode='r')); s.name.update({n:(k,i) for i,n in enumerate(names)}); new=[(k,i) for i,n in enumerate(names) if n[:11] not in s.shut]; s.where+=new; s.seen=np.concatenate([s.seen,np.zeros(len(new),np.int32)]); print(time.strftime('%H:%M:%S'),'new scenes',k,len(new),'in all',len(s.where),flush=True)
    def clip(s,at):
        k,i=at; e,ix,a=s.p[k]; z=cv2.imdecode(np.asarray(e[ix[i]:ix[i+1]]),1)[...,::-1]; return z.reshape(8,96,10,96,3).transpose(0,2,1,3,4).reshape(80,96,96,3),a[i]
def wander(e,a,z):
    """no scene comes twice in the same way: the eye stands nearer or farther and drifts, left and right may be swapped, light and loudness and pitch differ a little.  z: one draw for a whole scene.  e T B 96 96 3 (a stretch from look t0), a T B 10 64"""
    t0,k,A,C,m_,g,b_,col,sh,ld=z; T,B=e.shape[:2]; w=((torch.arange(T,device=DEV)+t0)/79)[:,None,None]; c=(A*(1-w)+C*w)*(1-k)[None,:,None]; o=torch.zeros(T,B,device=DEV); kk=k[None].expand(T,B)
    th=torch.stack([torch.stack([kk*m_,o,c[...,0]],2),torch.stack([o,kk,c[...,1]],2)],2).flatten(0,1); x=F.grid_sample(e.flatten(0,1).permute(0,3,1,2).half()/255,F.affine_grid(th,(T*B,3,64,64),align_corners=False).half(),padding_mode='border',align_corners=False).float().permute(0,2,3,1).view(T,B,64,64,3)*255
    x=((x-128)*g+128+b_)*col; ix=(torch.arange(64,device=DEV)[None]+sh[:,None]).clamp(0,63)[None,:,None].expand(T,B,10,64); return x.clamp(0,255),(a.float().gather(3,ix)+ld[:,None,None]).clamp(0,255)
def draw(B): u=lambda *z:torch.rand(*z,device=DEV); return (.5+.5*u(B),2*u(B,2)-1,2*u(B,2)-1,torch.where(u(B)<.5,-1.,1.),.7+.6*u(B,1,1,1),40*(u(B,1,1,1)-.5),.85+.3*u(B,1,1,3),torch.randint(-3,4,(B,),device=DEV),40*(u(B)-.5))
@torch.no_grad()
def exam(m,E,A,n=100):
    """as in exam.py 2-4: own sound out of 100 with ears covered; backwards; a strange sound"""
    was=m.training; m.eval(); hit=c=0; back=[]; odd=[]
    def run(e,a,deaf):
        with torch.autocast('cuda',torch.bfloat16): v,w=[torch.cat(x) for x in zip(*[m.sense(e[t:t+10],a[t:t+10],e[t-1] if t else None) for t in range(0,80,10)])]; y,_=m.live(v,w,m.fresh(e.shape[1],DEV),None,torch.full((80,e.shape[1]),deaf,device=DEV))
        return y.float(),v.float(),w.float()
    def off(y,v,w,only=None):
        M=m.marks(v,w); s=0
        for i,k in enumerate(AHEAD):
            for z in ((0,1) if only is None else (only,)): P=m.ahead(y[8:80-k],2*i+z); g=M[z][8+k:80]; q=m.warm[2*i+z].clamp(max=4.6).exp(); s=s+(torch.logsumexp(q*P@M[z][8::9].flatten(0,1).T,2)-q*(P*g).sum(2)).mean(0)
        return s
    for b in range(0,len(E),n):
        e=torch.from_numpy(np.asarray(E[b:b+n])).to(DEV).transpose(0,1); a=torch.from_numpy(np.asarray(A[b:b+n])).to(DEV).view(-1,80,10,64).transpose(0,1); y,v,w=run(e,a,True); mk=F.normalize(m.marks(v,w)[1][8:].mean(0),dim=-1); S=sum(m.ahead(y[8:80-k],2*i+1).mean(0)@mk.T for i,k in enumerate(AHEAD)); hit+=int((S.argmax(1)==torch.arange(len(S),device=DEV)).sum()); c+=len(S)
        back.append(off(*run(e.flip(0),a,True),0)>off(y,v,w,0)); odd.append(off(*run(e,a.roll(1,1),False))>off(*run(e,a,False)))
    m.train(was); torch.cuda.empty_cache(); return hit/c,float(torch.cat(back).float().mean()),float(torch.cat(odd).float().mean())
if __name__=='__main__':
    NAME,BIRTH,LAST=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); B=int(sys.argv[4]) if len(sys.argv)>4 else 96; T=40; say=lambda *x:print(time.strftime('%H:%M:%S'),*x,flush=True); QUICK=os.environ.get('QUICK')
    torch.manual_seed(BIRTH); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.benchmark=True; m=Mind().to(DEV); torch.save(m.state_dict(),f'{D}out/{NAME}_blank.pt'); S=Store(); r=np.random.default_rng(BIRTH); q=queue.Queue(4); over=lambda: 'END' in open(D+'out/gather.txt').read().split() if not QUICK else True
    WE,WA=np.load(D+'data/watch_eye.npy'),np.load(D+'data/watch_ear.npy')
    def bring():
        n=0; pool=[]
        with ThreadPoolExecutor(6) as ex:
            while True:
                if n%50==0: S.more()
                n+=1
                if len(pool)<B: pool=np.argsort(S.seen+r.random(len(S.seen)))[:min(25,len(S.seen)//B)*B]; r.shuffle(pool); S.seen[pool]+=1      # the least met first
                j,pool=pool[:B],pool[B:]; o=list(ex.map(lambda x:S.clip(S.where[x]),j)); q.put((torch.from_numpy(np.stack([x[0] for x in o],1)).pin_memory(),torch.from_numpy(np.stack([x[1] for x in o]).reshape(B,80,10,64).swapaxes(0,1).copy()).pin_memory()))
    threading.Thread(target=bring,daemon=True).start()
    opt=torch.optim.AdamW([{'params':[p for p in m.parameters() if p.ndim>1],'weight_decay':.02},{'params':[p for p in m.parameters() if p.ndim<2],'weight_decay':0}],lr=1,betas=(.9,.98)); h=m.fresh(B,DEV); was=None; t0=time.time(); L=[]; s=0; end=None; say('START',sys.argv)
    while end is None or s<end:
        if end is None and s%100==0 and over(): end=s+LAST; say('the gathering has ended; calming down over',LAST)
        e,a=q.get(); d=draw(B); z=torch.rand(B,device=DEV)
        for c in (0,1):
            u=2*s+c; lr=4e-4*min(1,(u+1)/500)*(1 if end is None else .02+.98*(.5+.5*np.cos(np.pi*(1-(end-s)/LAST)))); [x.update(lr=lr) for x in opt.param_groups]; ev,ea=wander(e[c*T:c*T+T].to(DEV,non_blocking=True),a[c*T:c*T+T].to(DEV,non_blocking=True),(c*T,)+d)
            shut=(z<.1).expand(T,B); deaf=((z>=.1)&(z<.4)).expand(T,B); p=ev.shape[0]//4
            with torch.autocast('cuda',torch.bfloat16): v,w=[torch.cat(x) for x in zip(*[checkpoint(m.sense,ev[t:t+p],ea[t:t+p],ev[t-1] if t else was,use_reentrant=False) for t in range(0,T,p)])]; y,h2=m.live(v,w,h,shut,deaf)
            l,hit=guess(m,y.float(),v.float(),w.float()); opt.zero_grad(set_to_none=True); l.mean().backward(); n=nn.utils.clip_grad_norm_(m.parameters(),1.)
            if torch.isfinite(n): opt.step(); h=h2.detach().float()
            else: say('a broken push thrown away'); h=m.fresh(B,DEV)
            was=ev[-1].detach(); L.append(torch.cat([l.detach(),hit]))
        s+=1
        if s%(20 if QUICK else 200)==0: x=torch.stack(L).mean(0).tolist(); L=[]; say(f'{s} {s/(time.time()-t0):.2f}/s, {len(S.where)} scenes, met {S.seen.mean():.1f} times | next of 768, sight/sound',' '.join(f'{x[6+2*i]:.2f}/{x[7+2*i]:.2f}' for i in range(3)),'| of 40 of its own scene',' '.join(f'{x[12+2*i]:.2f}/{x[13+2*i]:.2f}' for i in range(3)),f'| off {sum(x[:6])/6:.2f} | GB {torch.cuda.max_memory_allocated()/1e9:.1f}')
        if s%(40 if QUICK else 1000)==0 or s==end: o=exam(m,WE,WA); say('   400 scenes never lived: own sound of 100 %.3f | backwards %.3f | strange sound %.3f'%o); torch.save(m.state_dict(),f'{D}out/{NAME}.pt')
    say('END')
