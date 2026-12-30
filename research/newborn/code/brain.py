"""The new child's brain, first form (2026-12-30).  One net, everything from chance, nothing learnt elsewhere.
Principle from life: foresee what will be seen and heard next, and mend by what came.  One mood goes on from look to look and is never emptied.
Manner of an AI: one brain, many lives side by side.
  eye    the founder's newborn eye as it is (RetinaGPU, newborn=True): a sharp middle and four wider, coarser rings, each a picture that keeps its places; its jumps are inborn reflexes, not yet chosen by the brain.
  ear    64 bands of a cochlea-like scale, 20 slices a look, kept in eight places (when x low/high).
  body   four places kept free from the first day for its own joints, touch, insides (empty in film).
  inner  twelve places tied to no sense, whose activity only goes on.
  mood   every place has its own activity, carried by gates (the recurrent form of RVM, arXiv 2512.13684); this is activity, not a store: what is kept is only in the links.
  foresight  from the mood and the last look, a chosen while ahead (.2 to 2.8 s): what will be seen if the eye then looks here, or there, and what will be heard.  The place asked about is fixed before anything of what comes is known (the breaker found that the eye's real place gave the future away).  It draws it, and says it in its own terms (the target is a slow copy of its own senses).  Half of the time a few places of what comes are shown (ZWM, arXiv 2604.10333).
Each sense is weighed by how much it changes by itself, so that no sense drowns another (12-28).
Given by the designer: the eye, the ear's scale, the places, the whiles, the size, and that the world stays when its own eye moves (stay, restage), and that the drawing starts from two looks side by side at the asked place: what is there, and by how much it has just changed, four times louder (START; the maker's find of 12-30: through the mood alone the slide of things was squeezed out).  Not given: any name, any thing, any right answer."""
import sys, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0,'D:/ATANOR-experiments/2026-09-19/developmental-research/atanor_os/emerge')
D=384; NE,NA,NB,NI=80,8,4,12; NS=NE+NA; AHEAD=(1,2,4,8,14); GAIN=4.; EY=144      # a place of the eye: colours 48, strongest colours 48, what has just changed 48 (only the drawing's start uses the last)
class Norm(nn.LayerNorm):      # the same, without going back to full precision
    def forward(s,x):
        with torch.autocast('cuda',enabled=False): return F.layer_norm(x,s.normalized_shape,s.weight.to(x.dtype),s.bias.to(x.dtype),s.eps)
class Att(nn.Module):
    def __init__(s,d,h=6): super().__init__(); s.h=h; s.q,s.kv,s.o=nn.Linear(d,d),nn.Linear(d,2*d),nn.Linear(d,d)
    def forward(s,x,y=None):
        y=x if y is None else y; B,N,d=x.shape; f=lambda z:z.view(B,-1,s.h,d//s.h).transpose(1,2); k,v=s.kv(y).chunk(2,-1); return s.o(F.scaled_dot_product_attention(f(s.q(x)),f(k),f(v)).transpose(1,2).reshape(B,N,d))
class Block(nn.Module):
    def __init__(s,d,cross=False):
        super().__init__(); s.a,s.n1,s.n2=Att(d),Norm(d),Norm(d); s.m=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d)); s.c=Att(d) if cross else None
        if cross: s.n3=Norm(d)
    def forward(s,x,y=None):
        if s.c is not None: x=x+s.c(s.n3(x),y)
        x=x+s.a(s.n1(x)); return x+s.m(s.n2(x))
def wave(x,k): f=2.**torch.arange(k,device=x.device)*torch.pi; x=x[...,None]*f; return torch.cat([x.sin(),x.cos()],-1).flatten(-2)
class Brain(nn.Module):
    def __init__(s,enc=4,core=4,fore=4):
        super().__init__(); s.eye=nn.ModuleList(nn.Linear(EY,D) for _ in range(5)); s.ear=nn.ModuleList(nn.Linear(160,D) for _ in range(2)); s.gaze=nn.Linear(16,D); s.body=nn.Parameter(torch.randn(NB,D)*.02); s.inner=nn.Parameter(torch.randn(NI,D)*.02)
        s.pos=nn.Parameter(torch.randn(NS+1+NB,D)*.02); s.none=nn.Parameter(torch.randn(2,D)*.02)
        s.enc=nn.ModuleList(Block(D) for _ in range(enc)); s.en=Norm(D)
        s.core=nn.ModuleList(Block(D,True) for _ in range(core)); s.hn,s.sn=Norm(D),Norm(D); s.gu,s.gr=nn.Linear(2*D,D),nn.Linear(2*D,D)
        s.blank=nn.Parameter(torch.randn(NS,D)*.02); s.when=nn.Linear(16,D); s.fore=nn.ModuleList(Block(D,True) for _ in range(fore)); s.fn,s.kn=Norm(D),Norm(D)
        s.stay=nn.Parameter(torch.ones(7,len(AHEAD))*.8); s.usual=nn.Parameter(torch.zeros(NE,48)); s.hum=nn.Parameter(torch.zeros(NA,160)); s.see=nn.ModuleList(nn.Linear(D,48) for _ in range(5)); s.hear=nn.ModuleList(nn.Linear(D,160) for _ in range(2)); s.own=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
        nn.init.constant_(s.gu.bias,-1.); [nn.init.zeros_(q) for f in (*s.see,*s.hear) for q in f.parameters()]      # newly born, it expects that things stay
    # -- what the senses hand over, cut into places
    @staticmethod
    def cut_eye(r):      # B 27 16 16 -> B 80 96  (colours 48, then the strongest colour of the ring 48)
        B=r.shape[0]; c=r[:,:15].view(B,5,3,16,16); p=torch.cat([torch.zeros_like(c[:,:1]),r[:,15:].view(B,4,3,16,16)],1); f=lambda z:z.unfold(3,4,4).unfold(4,4,4).permute(0,1,3,4,2,5,6).reshape(B,80,48); return torch.cat([f(c),f(p)],2)
    @staticmethod
    def cut_ear(a): B=a.shape[0]; return a.view(B,4,5,2,32).permute(0,3,1,2,4).reshape(B,8,160)      # B 20 64 -> low x 4 whiles, high x 4 whiles
    def lay(s,e,a):
        if e.shape[-1]<EY: e=torch.cat([e,e.new_zeros(*e.shape[:2],EY-e.shape[-1])],2)
        return torch.cat([torch.cat([f(e[:,16*i:16*i+16]) for i,f in enumerate(s.eye)],1),torch.cat([f(a[:,4*i:4*i+4]) for i,f in enumerate(s.ear)],1)],1)
    def sense(s,e,a,g,shut=None,deaf=None):      # B looks at once -> B 93 D
        x=s.lay(e*2-1,a)
        if shut is not None: x=torch.cat([torch.where(shut[:,None,None],s.none[0].to(x.dtype),x[:,:NE]),torch.where(deaf[:,None,None],s.none[1].to(x.dtype),x[:,NE:])],1)
        x=torch.cat([x,s.gaze(wave(g,4))[:,None],s.body.expand(len(x),-1,-1).to(x.dtype)],1)+s.pos
        for b in s.enc: x=b(x)
        return s.en(x)
    def fresh(s,n,dev): return torch.zeros(n,NS+1+NB+NI,D,device=dev)
    def live(s,x,m):      # one look further
        x=torch.cat([x,s.inner.expand(len(x),-1,-1).to(x.dtype)],1); y=s.sn(m.to(x.dtype)); z=torch.cat([x,y],2); r,u=s.gr(z).sigmoid(),s.gu(z).sigmoid(); h=x; y=r*y
        for b in s.core: h=b(h,y)
        return (1-u)*m.to(x.dtype)+u*s.hn(h)
    def foresee(s,m,g,g2,j,e1,a1,e2=None,a2=None,hint=0,was=None,more=None,tell=None,dark=None):
        """from the mood m: what will be there AHEAD[j] looks on, if its eye is then at g2; e1, a1: the look and sound now, from which the drawing starts (the usual picture and how far it trusts that things stay are learnt).  hint: how many places of what comes are shown.  dark: for these no picture is handed over at all, neither to start from nor to fall back on but the usual one; what is painted has to come out of the mood"""
        B=len(m); j=torch.as_tensor(j,device=m.device).expand(B); k=torch.tensor(AHEAD,device=m.device,dtype=torch.float32)[j]; q=s.blank.expand(B,-1,-1)
        if hint:
            x=s.lay(e2*2-1,a2); w=torch.rand(B,NS,device=m.device).argsort(1)[:,:hint]; see=torch.zeros(B,NS,dtype=torch.bool,device=m.device).scatter_(1,w,True); q=torch.where(see[...,None],x.to(q.dtype),q)
        else: see=None
        base=restage(e1[...,:48],g,g2)*2-1; on=goes(a1); x0=s.lay(torch.cat([base,torch.zeros_like(base),torch.zeros_like(base) if was is None else (base-(was*2-1))*GAIN],-1),on)
        if dark is not None: x0=torch.cat([torch.where(dark[:,None,None],torch.zeros_like(x0[:,:NE]),x0[:,:NE]),x0[:,NE:]],1); base=torch.where(dark[:,None,None],s.usual.to(base.dtype),base)
        q=q+(x0 if see is None else torch.where(see[...,None],torch.zeros_like(x0),x0))      # was: the look before, read again at the asked place (nothing changed, if it is not known)
        at=s.when(torch.cat([wave(k[:,None]/16,4),wave(k[:,None].log2()/4,4)],1))[:,None]+s.gaze(wave(g2,4))[:,None]; q=q+s.pos[:NS]+at; y=torch.cat([s.kn(m),s.gaze(wave(g,4))[:,None].to(m.dtype)],1)
        if more is not None: q=torch.cat([q,more+at],1)      # for the body: further things asked about, further things told; in film neither
        if tell is not None: y=torch.cat([y,tell.to(y.dtype)],1)
        for b in s.fore: q=b(q,y)
        q=s.fn(q); st=s.stay.t()[j]; b=s.usual+(base-s.usual)*st[:,:5].repeat_interleave(16,1)[...,None]; c=s.hum+(on-s.hum)*st[:,5:].repeat_interleave(4,1)[...,None]
        return torch.cat([f(q[:,16*i:16*i+16]) for i,f in enumerate(s.see)],1).float()+b,torch.cat([f(q[:,NE+4*i:NE+4*i+4]) for i,f in enumerate(s.hear)],1).float()+c,q,see
def goes(a): return a.view(-1,2,4,160).mean(2,keepdim=True).expand(-1,2,4,160).reshape(-1,8,160)      # the last sound goes on
def boxes(g,r,H=256): w=16*2**r; return (g*H-w/2).clamp(0,H-w).floor(),w      # where ring r lies when the eye is at g (as the founder's eye cuts it)
def restage(x,g,g2):
    """what the eye would have if nothing in the world changed and only the eye went from g to g2: B 80 48 (0..1) -> the same.
    Every place of the new look is taken from the sharpest old ring, not sharper than its own, that covered it.  Born with: the world stays when I move my eye."""
    B=len(x); p=x.float().view(B,5,4,4,3,4,4).permute(0,1,4,2,5,3,6).reshape(B,5,3,16,16); o=[]
    for r in range(5):
        a,w=boxes(g2,r); c=(torch.arange(16,device=x.device)+.5)*w/16; X=a[:,:1]+c; Y=a[:,1:]+c; out=None
        for q in range(4,r-1,-1):
            b,u=boxes(g,q); gx,gy=(X-b[:,:1])/u*2-1,(Y-b[:,1:])/u*2-1; G=torch.stack([gx[:,None].expand(B,16,16),gy[:,:,None].expand(B,16,16)],3); v=F.grid_sample(p[:,q],G,mode='bilinear',padding_mode='border',align_corners=False); i=((G.abs()<=1).all(3))[:,None]; out=v if out is None else torch.where(i,v,out)
        o.append(out)
    c=torch.stack(o,1); return c.unfold(3,4,4).unfold(4,4,4).permute(0,1,3,4,2,5,6).reshape(B,80,48)
class Ear:
    """64 bands of a cochlea-like scale, 100 slices a second, loudness in logs, about -1..1"""
    def __init__(s,dev):
        import numpy as np
        f=np.linspace(0,8000,257); m=lambda x:2595*np.log10(1+x/700); p=np.linspace(m(50),m(7600),66); h=700*(10**(p/2595)-1); B=np.stack([np.maximum(0,np.minimum((f-h[i])/(h[i+1]-h[i]),(h[i+2]-f)/(h[i+2]-h[i+1]))) for i in range(64)]); s.B=torch.tensor(B/np.maximum(B.sum(1,keepdims=True),1e-6),dtype=torch.float32,device=dev); s.w=torch.hann_window(400,device=dev)
    def __call__(s,x):      # N, L*3200 (int16) -> N L 20 64
        x=x.float()/32768; N=len(x); p=torch.stft(F.pad(x,(256,256-160)),512,160,400,s.w,center=False,return_complex=True); p=p.real**2+p.imag**2; return (((p.transpose(1,2)@s.B.T+1e-7).log10()+4)/3).view(N,-1,20,64)
class View:
    """the head's round picture through the newborn eye.  Its jumps are its own; what slides by itself it follows"""
    def __init__(s,n,dev,H=256,seed=0):      # seed: the eye's own dice (12-31).  The canon eye threw the program's common dice, from the reader's thread: no two walks of one birth were alike
        from eye_gpu import RetinaGPU
        class Quick(RetinaGPU):      # the same eye; its look for "more above than below" done in one go instead of place by place (checked equal in t3.py)
            def topheavy(q,rgb):
                g=(0.299*rgb[...,0]+0.587*rgb[...,1]+0.114*rgb[...,2])[:,None]; kx=torch.tensor([[-1.,0,1],[-2,0,2],[-1,0,1]],device=q.dev)[None,None]; gp=F.pad(g,(1,1,1,1),mode='reflect'); e=(F.conv2d(gp,kx).abs()+F.conv2d(gp,kx.transpose(2,3)).abs())[:,0].flatten(1)
                if not hasattr(q,'ups'):
                    z=min(64,q.H,q.W); h=z//2; px=(q.cand[:,0]*q.W).long().tolist(); py=(q.cand[:,1]*q.H).long().tolist(); q.ups=torch.zeros(2,q.H*q.W,len(px),device=q.dev)
                    for j,(x,y) in enumerate(zip(px,py)):
                        x0,y0=min(max(x-h,0),q.W-z),min(max(y-h,0),q.H-z); m=torch.zeros(2,q.H,q.W,device=q.dev); m[0,y0:y0+h,x0:x0+z]=1/(h*z); m[1,y0+h:y0+z,x0:x0+z]=1/(h*z); q.ups[...,j]=m.flatten(1)
                up,dn=e@q.ups[0],e@q.ups[1]; return ((up-dn)/(up+dn+1e-6)).clamp(min=0)
            @torch.no_grad()
            def choose(q,scores,rgb=None,t=None,span=1.0,which=None):      # line for line the canon's, but the small shaking of the choice comes from its own dice (checked equal to the bit in maker/eye_dice.py)
                nb=q.nb; now=q._now(t); k=len(q.cand); sc=torch.zeros(q.n,k,device=q.dev) if scores is None else scores.to(q.dev).float().clone()
                if rgb is not None and nb["top_w"]>0: sc=sc+q.topheavy(rgb)*nb["top_w"]*span
                lo,hi=torch.finfo(torch.float32).tiny,1-torch.finfo(torch.float32).eps; z=lo+torch.rand(sc.shape,generator=q.dice)*(hi-lo); sc=sc+(-.02*(-z.log()).log()).to(q.dev)
                sc[(now-q.ior)<nb["ior"]]=-float("inf"); ok=(q.quiet() if which is None else which.to(q.dev))&((now-q.last_jump)>nb["latency"]); owed=ok&(q.pending>=0); pick=torch.where(owed,q.pending,sc.argmax(1)); ok=ok&(owed|torch.isfinite(sc.max(1).values)); tgt=q.cand[pick.clamp(min=0)]
                f=torch.where(owed,torch.ones_like(q.cx),torch.full_like(q.cx,nb["hypo"])); q.cx=torch.where(ok,q.cx+f*(tgt[:,0]-q.cx),q.cx); q.cy=torch.where(ok,q.cy+f*(tgt[:,1]-q.cy),q.cy); b=torch.arange(q.n,device=q.dev); land=ok&owed; q.ior[b[land],pick[land]]=now
                q.pending=torch.where(ok&~owed,pick,torch.where(ok,torch.full_like(q.pending,-1),q.pending)); q.last_jump=torch.where(ok,now,q.last_jump); q.saccades+=ok.long(); return torch.where(ok,pick,torch.full_like(pick,-1))
        s.n,s.dev=n,dev; s.eye=Quick(n,H,H,device=dev,newborn=True,fov_deg=(110.,110.)); s.eye.dice=torch.Generator().manual_seed(seed); y,x=torch.meshgrid(torch.arange(H,device=dev)-H/2+.5,torch.arange(H,device=dev)-H/2+.5,indexing='ij'); s.round=((x*x+y*y)<(H/2-1)**2).float()[None,...,None]; s.t=0.; s.old=None
    @torch.no_grad()
    def peek(s,rgb,g):      # what the eye would get at g, without going there: B 256 256 3 (0..255) -> B 80 48 (0..1)
        o=[]
        for r in range(5):
            a,w=boxes(g,r); a=a.long(); o.append(s.eye._area(s.eye._crop(rgb,a[:,0],a[:,1],w,w).float(),16,16)/255)
        c=torch.stack(o,1); return c.unfold(3,4,4).unfold(4,4,4).permute(0,1,3,4,2,5,6).reshape(len(rgb),80,48)
    @staticmethod
    def colour(z):      # yuv420 N 384 256 -> N 256 256 3, 0..255
        y=z[:,:256].float(); u,v=[F.interpolate(z[:,k:k+64].reshape(-1,1,128,128).float(),scale_factor=2)[:,0]-128 for k in (256,320)]; y=(y-16)*1.164; return torch.stack([y+1.596*v,y-.392*u-.813*v,y+2.017*u],3).clamp(0,255)
    def look(s,rgb):
        rgb=rgb*s.round; g=F.avg_pool2d(rgb.mean(3)[:,None],4)[:,0]
        if s.old is not None: s.eye.follow_slide(s.old,g)
        s.now=rgb; s.old=g; at=torch.stack([s.eye.cx,s.eye.cy],1).clone(); r=s.eye.look(rgb,t=s.t); s.eye.choose(None,rgb=rgb,t=s.t); s.eye._clamp(); s.t+=.2; return r,at
