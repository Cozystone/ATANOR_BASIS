"""One look and one thought, recorded once on the card and played again (maker, 12-31).
 The founder's newborn eye is not changed: the same reckoning in the same order as brain.View over eye_gpu.RetinaGPU(newborn), only without the places where the card had to wait for the processor (a choice by yes/no is written as a choice between two values).  Checked to the bit against View (fast/t_eye.py).
   L=Look(View, Brain or None)   e,at=L.first(pic)            the first look goes the old way (or L.take(pic,e,at) after looks of the old way)
                                 L.go(pin,a) -> l,v           pin: the picture in pinned memory (door_fast) ; reads and writes L.h ; e, at stand in L.e, L.at
 what a new body needs: L.reborn(i)"""
import torch,torch.nn.functional as F,sys,os; sys.path.insert(0,'D:/ATANOR-experiments/2026-09-19/developmental-research/atanor_os/emerge'); from eye_gpu import phase_shift,INERTIA,GRID,FOVEA
class Look:
    def __init__(s,V,B=None,record=True,top=19,left=9):
        torch.set_num_threads(1)      # the eye's dice are drawn on the processor: over some 30,000 numbers torch would keep all cores spinning for it
        s.V,s.E,s.B,s.record,s.top,s.left=V,V.eye,B,record,top,left; s.g=None; s.n=V.n; s.dev=V.dev; assert s.E.H==s.E.W==128 and s.E.newborn and not s.E.attend
    def canvas(s,p): x=torch.zeros(s.n,128,128,3,device=s.dev); x[:,s.top:s.top+p.shape[1],s.left:s.left+p.shape[2]]=p.to(s.dev).float(); return x
    def first(s,p,h=None,a=None): return s.take(p,*s.V.look(s.canvas(p)),h,a)
    def take(s,p,e,at,h=None,a=None):      # go on from an eye that has looked already: p the picture it saw last, e and at what it got
        E=s.E; k=len(E.cand); z=lambda *q,t=torch.float: torch.zeros(*q,dtype=t,device=s.dev); s.e,s.at=e.clone(),at.clone(); E.topheavy(s.canvas(p)); s.a_,s.gray,s.G=z(s.n,3,128,128,t=torch.half),z(s.n,1,128,128),z(s.n,1,128,128); s.box=(slice(None),slice(None),slice(s.top,s.top+p.shape[1]),slice(s.left,s.left+p.shape[2])); s.m=s.V.round[0][s.box[2],s.box[3]].byte()[None]; assert bool(((s.V.round==0)|(s.V.round==1)).all()); s.pic=z(*p.shape,t=torch.uint8); s.now=z((),t=torch.float64); s.dice=z(s.n,k); s.now_=torch.zeros((),dtype=torch.float64).pin_memory(); s.dice_=torch.zeros(s.n,k).pin_memory(); s.old=s.V.old.clone(); s.num=torch.arange(k,device=s.dev)
        for q in('cx','cy','noise','change','last_jump','ior','pending','prev','saccades'): setattr(E,q,getattr(E,q).clone())
        gy,gx=torch.meshgrid(torch.arange(GRID,device=s.dev,dtype=torch.float32),torch.arange(GRID,device=s.dev,dtype=torch.float32),indexing='ij'); s.gy,s.gx=gy,gx; s.i=torch.arange(s.n,device=s.dev)[:,None,None]; s.kx=torch.tensor([[-1.,0,1],[-2,0,2],[-1,0,1]],device=s.dev)[None,None]
        if s.B is not None: s.h=h.clone(); s.a=a.clone(); s.think()
        return s.e,s.at
    @torch.no_grad()
    def crop(s,x,x0,y0,w): r=torch.arange(w,device=s.dev)[None]; iy=(y0[:,None]+r).clamp(0,127); ix=(x0[:,None]+r).clamp(0,127); return x[s.i,iy[:,:,None],ix[:,None,:]]
    @torch.no_grad()
    def see(s):
        E,nb,W=s.E,s.E.nb,128; p=s.pic*s.m; gray=s.gray; gray[s.box]=torch.mean(p,3,dtype=torch.float32)[:,None]; a=s.a_; a[s.box]=p.permute(0,3,1,2).half(); g=F.avg_pool2d(gray,4)[:,0];      # whole numbers 0..255: half precision holds them, their sums and halves exactly (512 at most), so everything below comes out to the bit as with full numbers, for a third of the way through memory
        now=s.now; cx,cy=E.cx,E.cy; w_=torch.where
        sh,conf=phase_shift(s.old,g); ok=(conf>nb['slide_conf'])&~E.turning; cx=w_(ok,cx+sh[:,0],cx); cy=w_(ok,cy+sh[:,1],cy); cx,cy=cx.clamp(.05,.95),cy.clamp(.05,.95); s.old.copy_(g); s.at.copy_(torch.stack([cx,cy],1))
        pcx,pcy=cx,cy; px,py=cx*W,cy*W; f=FOVEA//2; al=a.permute(0,2,3,1); lv=[s.crop(al,(px-f).clamp(0,W-FOVEA).long(),(py-f).clamp(0,W-FOVEA).long(),FOVEA).permute(0,3,1,2).float()]; pk=[]; opp=torch.sub(a*1.5,a.sum(1,keepdim=True),alpha=.5).clamp_(min=0); ol=opp.permute(0,2,3,1)      # opp: how far each colour stands above the mean of the two others
        for w in(32,64): x0,y0=(px-w/2).clamp(0,W-w).long(),(py-w/2).clamp(0,W-w).long(); lv.append(F.avg_pool2d(s.crop(al,x0,y0,w).permute(0,3,1,2).float(),w//16)); pk.append(F.max_pool2d(s.crop(ol,x0,y0,w).permute(0,3,1,2),w//16).float())
        lv.append(F.avg_pool2d(a.float(),8)); pk.append(F.max_pool2d(opp,8).float())
        s.e.copy_((torch.cat([*lv,lv[-1],*pk,pk[-1]],1)/255.).clamp(0,1))
        g=F.adaptive_avg_pool2d(gray,(GRID,GRID))[:,0]; new=E.prev[:,0,0]<0; d=(g-E.prev).abs(); d=w_(new[:,None,None],torch.zeros_like(d),d); E.prev.copy_(g); tot=d.sum((1,2)); ty=(d*s.gy).sum((1,2))/tot.clamp(min=1e-9)/(GRID-1); tx=(d*s.gx).sum((1,2))/tot.clamp(min=1e-9)/(GRID-1); mv=tot>1e-6; cx=w_(mv,INERTIA*cx+(1-INERTIA)*tx,cx); cy=w_(mv,INERTIA*cy+(1-INERTIA)*ty,cy)
        change=d.mean((1,2)); still=~E.turning; noise=w_(still,.98*E.noise+.02*torch.minimum(change,3*E.noise),E.noise); dist=(cx-pcx).abs()+(cy-pcy).abs(); go=still&(change>=3*noise)&(dist>nb['min_jump'])&(now-E.last_jump>nb['latency']); q=nb['hypo']; cx=w_(go,pcx+q*(cx-pcx),pcx); cy=w_(go,pcy+q*(cy-pcy),pcy); last=w_(go,now,E.last_jump); none=torch.full_like(E.pending,-1); pend=w_(go,none,E.pending); jumps=E.saccades+go.long()      # the jump to what changed
        G=s.G; G[s.box]=(0.299*p[...,0]+0.587*p[...,1]+0.114*p[...,2])[:,None]; gp=F.pad(G,(1,1,1,1),mode='reflect'); ed=(F.conv2d(gp,s.kx).abs()+F.conv2d(gp,s.kx.transpose(2,3)).abs())[:,0].flatten(1); up,dn=ed@E.ups[0],ed@E.ups[1]; top=((up-dn)/(up+dn+1e-6)).clamp(min=0)
        sc=torch.zeros_like(s.dice)+top*nb['top_w']*1.; sc=sc+s.dice; sc=sc.masked_fill((now-E.ior)<nb['ior'],-float('inf')); ok=((~E.turning)&(change<3*noise))&((now-last)>nb['latency']); owed=ok&(pend>=0); pick=w_(owed,pend,sc.argmax(1)); ok=ok&(owed|torch.isfinite(sc.max(1).values)); tgt=E.cand[pick.clamp(min=0)]; f=w_(owed,torch.ones_like(cx),torch.full_like(cx,q)); cx=w_(ok,cx+f*(tgt[:,0]-cx),cx); cy=w_(ok,cy+f*(tgt[:,1]-cy),cy)      # the jump of its own accord
        E.ior.copy_(w_((ok&owed)[:,None]&(s.num==pick[:,None]),now,E.ior)); E.pending.copy_(w_(ok&~owed,pick,w_(ok,none,pend))); E.last_jump.copy_(w_(ok,now,last)); E.saccades.copy_(jumps+ok.long()); E.cx.copy_(cx.clamp(.05,.95)); E.cy.copy_(cy.clamp(.05,.95)); E.noise.copy_(noise); E.change.copy_(change)
    @torch.no_grad()
    def think(s):
        with torch.autocast(s.dev,dtype=torch.bfloat16,cache_enabled=False): l,v,h=s.B.step(s.B.see(s.e,s.at,s.a),s.h)
        l,v,h=l.float(),v.float(),h.float()
        if not hasattr(s,'l'): s.l,s.v=l.clone(),v.clone(); s.hn=h.clone()
        else: s.l.copy_(l); s.v.copy_(v); s.hn.copy_(h)
    def both(s):
        s.see()
        if s.B is not None: s.think()
    @torch.no_grad()
    def go(s,pin):      # with a brain: the doing before (s.a) and the mood (s.h) must stand there already
        E=s.E; lo,hi=torch.finfo(torch.float32).tiny,1-torch.finfo(torch.float32).eps; z=lo+torch.rand(s.dice.shape,generator=E.dice)*(hi-lo); s.dice_.copy_(-.02*(-z.log()).log()); s.now_.fill_(s.V.t); s.pic.copy_(pin,non_blocking=True); s.dice.copy_(s.dice_,non_blocking=True); s.now.copy_(s.now_,non_blocking=True); s.V.t+=.2
        if s.record and s.g is None and hasattr(s,'warm'): torch.cuda.synchronize(); s.g=torch.cuda.CUDAGraph(); s.keep=[q.clone() for q in s.state()]; s.capture(); [a.copy_(b) for a,b in zip(s.state(),s.keep)]
        if s.g is not None: s.g.replay()
        else: s.both(); s.warm=1
        return s.e,s.at
    def capture(s):
        with torch.cuda.graph(s.g): s.both()
    def state(s): E=s.E; return [E.cx,E.cy,E.noise,E.change,E.last_jump,E.ior,E.pending,E.prev,E.saccades,s.old,s.e,s.at]
    def reborn(s,i): s.E.reset(i)
