"""Foreseeing place by place (12-28).  `small.py` showed where the hand sense fails: not where the thing moved is small, but where what a movement does depends on where one stands (ms_pacman .52, kangaroo .62; enduro .84).  It knew "this button is left", not "here left is a wall": a habit.  Its foresight had one word for the whole scene.
Now it also foresees, for each of the 8x8 places of its own eye, what will have changed there if it holds a movement for 1, 4 or 16 looks: from what stands at that place and round about, and from its whole state.
Given by the designer: that the eye keeps its places (they are in its third layer anyway; place is born with), that foresight looks only near by (two places round), the three strokes.  No reward, no rule for any movement."""
import torch, torch.nn as nn, torch.nn.functional as F; from strokes import Strokes, held_from; from brain import Z
PST=(1,4,16); PZ=128
class Placed(Strokes):
    def __init__(s,c=256):
        super().__init__(); from strokes import ST; s.pz=nn.Sequential(nn.LayerNorm(s.H+len(ST)*Z),nn.Linear(s.H+len(ST)*Z,c)); s.pf=nn.Conv2d(192,c,3,1,1); s.pp=nn.Parameter(torch.randn(c,8,8)*.1); s.pm=nn.Sequential(nn.GELU(),nn.Conv2d(c,c,3,1,1),nn.GELU(),nn.Conv2d(c,PZ*len(PST),1)); s.mark=nn.Conv2d(192,PZ,1); s.keen2=nn.Parameter(torch.tensor(2.3)); s.sure2=nn.Parameter(torch.tensor(0.))
    def sense(s,eye,ear,was=None,places=False):
        if not places: return super().sense(eye,ear,was)
        x=eye.float()/127.5-1; T,n=x.shape[:2]; p=torch.cat([(x[:1] if was is None else was.float()[None]/127.5-1),x[:-1]]); f=s.eye.net[:9](torch.cat([x,x-p],4).flatten(0,1).permute(0,3,1,2)); return s.eye.net[9:](f).view(T,n,-1),s.ear(ear.float().flatten(0,1)/64-2).view(T,n,-1),f.view(T,n,192,8,8)
    def there(s,z,f,k):
        """z: n x (state with the movement); f: n 192 8 8, what stands where now -> n PZ 8 8, what will have changed at each place"""
        return F.normalize(s.pm(s.pz(z)[...,None,None]+s.pf(f)+s.pp).float()[:,k*PZ:(k+1)*PZ],dim=1)
    def came_there(s,df): return F.normalize(s.mark(df).float(),dim=1)
def moved(a,b): return F.max_pool2d(((a.float()-b.float()).abs().amax(-1)>30).float()[:,None],8)[:,0]>0      # which of the 8x8 places changed to the eye
def lessons(m,y0,e,f,d,five,zw,Zs,n=512,cells=2048):
    """at every place that changed: which change was it, among all others; and, by all places together, which of this body's movements was it"""
    T,B=y0.shape[:2]; P=five.shape[1]; F5=torch.cat([five[1:],five[-1:]]); f0=f.detach(); loss=0; info=[]
    for k,s in enumerate(PST):
        go=held_from(d,s); go[:,P:]=False; i=go.flatten().nonzero()[:,0]; i=i[torch.randperm(len(i),device=i.device)[:n]]; t,b=i//B,i%B
        if len(i)<8: info+=[y0.new_zeros(()),y0.new_zeros(())]; continue
        ch=moved(e[t+s,b],e[t,b]); C=m.came_there(f0[t+s,b]-f0[t,b]); now=f[t,b]; q=m.there(zw[t,b],now,k); at=ch.nonzero(); at=at[torch.randperm(len(at),device=at.device)[:cells]]; u=q[at[:,0],:,at[:,1],at[:,2]]; c=C[at[:,0],:,at[:,1],at[:,2]]; L=torch.arange(len(at),device=i.device); a=u@c.T*m.keen2.clamp(max=4.6).exp(); loss=loss+(F.cross_entropy(a,L)+F.cross_entropy(a.T,L))/2; info.append((a.argmax(1)==L).float().mean())
        same=torch.ones(len(i),dtype=torch.bool,device=i.device)
        for j in range(1,s+1): same&=(five[t+j,b]==five[t,b]).all(1)
        F4=F5[t,b][:,1:]; ok=F4!=d[t,b][:,None]; hit=F4==d[t+1,b][:,None]; g=((hit&ok).any(1)&same&ch.any(2).any(1)).nonzero()[:,0]
        if len(g)<8: info.append(y0.new_zeros(())); continue
        W=ch[g].float(); W=W/W.sum((1,2),keepdim=True).sqrt(); A=torch.stack([((m.there(z[t[g],b[g]],now[g],k)*C[g]).sum(1)*W).sum((1,2)) for z in Zs],1)*m.sure2.clamp(max=3).exp(); A=A.masked_fill(~ok[g],-1e4); l=hit[g].long().argmax(1); loss=loss+F.cross_entropy(A,l); info.append((A.argmax(1)==l).float().mean())
    return loss,torch.stack(info)
@torch.no_grad()
def life(m,o,last,dev='cuda'):
    import numpy as np; t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).to(dev); e,a,d=[t(i).transpose(0,1)[-last:] for i in (0,1,2)]; d=d.long(); B=len(o); h=m.fresh(B,dev); mem=m.start(B,dev)
    with torch.autocast('cuda',torch.bfloat16):
        for s in range(0,last,40): v,w,f=[torch.cat(z) for z in zip(*[m.sense(e[j:j+20],a[j:j+20],e[j-1] if j else None,True) for j in range(s,min(s+40,last),20)])] if last>=20 else m.sense(e,a,None,True); y,h=m.live(v,w,h,did=d[s:s+40]); tr=m.lay(mem,y,v,d[s:s+40]); mem=m.keep(tr)
    return e,a,f[-1].float(),y[-1],tr
@torch.no_grad()
def wants(m,X,last=240,off=16,k=2,dev='cuda',tell=False):
    """as strokes.wants (plain form, no other end is seen): five movements from one moment, one end is wanted; place by place.  blind .20"""
    import numpy as np; was=m.training; m.eval(); R=[]
    for b in range(0,len(X),25):
        o=X[b:b+25]; B=len(o); e,a,f,h,tr=life(m,o,last,dev); five=torch.from_numpy(np.stack([x[3] for x in o])).to(dev).long(); be=torch.from_numpy(np.stack([x[4][:,off-1-(off>1):off] for x in o])).to(dev); ba=torch.from_numpy(np.stack([x[5][:,off-1] for x in o])).to(dev)
        with torch.autocast('cuda',torch.bfloat16): fe=m.sense(be[:,:,-1].flatten(0,1)[None],ba.flatten(0,1)[None],be[:,:,0].flatten(0,1) if off>1 else e[-1].repeat_interleave(5,0),True)[2][0].float(); q=torch.stack([m.there(m.about(h,five[:,j],tr),f,k) for j in range(5)],1)
        C=m.came_there(fe-f.repeat_interleave(5,0)).view(B,5,PZ,8,8); W=moved(be[:,:,-1].flatten(0,1),e[-1].repeat_interleave(5,0)).view(B,5,8,8).float(); R.append((torch.einsum('bjzxy,bwzxy,bwxy->bwj',q,C,W).argmax(2)==torch.arange(5,device=dev)).float().flatten())
    m.train(was); R=torch.cat(R); return R.cpu() if tell else float(R.mean())
@torch.no_grad()
def whose(m,X,last=240,dev='cuda',tell=False):
    """two movements from one moment, which outcome is whose; place by place.  blind .50"""
    import numpy as np; was=m.training; m.eval(); R=[]
    for b in range(0,len(X),25):
        o=X[b:b+25]; e,a,f,h,tr=life(m,o,last,dev); g=[torch.from_numpy(np.stack([x[i] for x in o])).to(dev) for i in (5,6)]
        with torch.autocast('cuda',torch.bfloat16): q=[m.there(m.about(h,torch.tensor([x[i] for x in o],device=dev),tr),f,0) for i in (3,4)]; p=[m.sense(x[None],a[-1:],e[-1],True)[2][0].float() for x in g]
        c=[m.came_there(x-f) for x in p]; W=[moved(x,e[-1]).float() for x in g]; s=lambda i,j:((q[i]*c[j]).sum(1)*W[j]).sum((1,2)); z=s(0,0)+s(1,1)-s(0,1)-s(1,0); R.append((z>0).float()+.5*(z==0).float())
    m.train(was); R=torch.cat(R); return R.cpu() if tell else float(R.mean())
