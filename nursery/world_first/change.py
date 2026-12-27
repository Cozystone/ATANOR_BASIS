"""Foreseeing what will change, beside foreseeing what will be (12-27).  The scene a look on is nearly the scene now, whatever the hand does (two outcomes of two movements are .97 alike to the child's eye), so the old lesson hardly asks what the hand brings about.  This one asks: of all the changes of the last eighty looks, and of those met by the other lives, which one comes next?  Still foresight and nothing else.  Designer-given: that change is a thing to foresee.
First version (21:10-21:17) broke both children: where nothing changed it divided by almost nothing and the push ran to 2e9.  Now still looks are left out and the eye is not touched by this lesson."""
import torch, torch.nn as nn, torch.nn.functional as F; from hands import Handed; from recall import Recalling; from brain import Z
class Change:
    def grow(s,o=512): s.alter=nn.Sequential(nn.Linear(s.H,512),nn.GELU(),nn.Linear(512,Z)); s.turn=nn.Linear(o,Z,bias=False); s.keen=nn.Parameter(torch.tensor(2.3)); s.sure=nn.Parameter(torch.tensor(2.3)); return s
    def coming(s,z): return F.normalize(s.alter(z).float(),dim=-1)
    def came(s,dv): x=s.turn(dv.detach().float()/8).float(); return x/(x.square().sum(-1,keepdim=True)+.01).sqrt()      # the eye itself is not rewritten by this lesson
    def lesson(s,z,v,n=768):
        T,B=z.shape[:2]; p=(s.own if hasattr(s,'own') else s.coming)(z[:-1]); dv=(v[1:]-v[:-1]).detach(); live=dv.norm(dim=2)>.5; c=s.came(dv); k=s.keen.clamp(max=4.6).exp(); a=torch.einsum('tbz,sbz->tbs',p,c)*k; L=torch.arange(T-1,device=z.device)[:,None].expand(T-1,B); a=a.masked_fill(~live.T[None],-1e4); i=live.flatten().nonzero()[:,0]; i=i[torch.randperm(len(i),device=z.device)[:n]]; q=p.flatten(0,1)[i]@c.flatten(0,1)[i].T*k; w=torch.arange(len(i),device=z.device)
        return F.cross_entropy(a.flatten(0,1)[live.flatten()],L.flatten()[live.flatten()])+(F.cross_entropy(q,w)+F.cross_entropy(q.T,w))/2,(a.argmax(2)==L)[:,:64][live[:,:64]].float().mean()
def mine(m,y,v,d,w,tr,hands=64,K=4):
    """Was that me, and which movement of mine?  At the looks where it changes its movement: under each of a few movements it made a little while ago, and the one it now makes, it foresees the change; the one really made should fit best what then came.  Its own movements are known to it from within (an efference copy); nobody tells it anything.  The movement it was just holding is left out on both sides, so that 'I mostly go on as before' is of no use."""
    T=len(y); Y,W,D=y[:,:],w,d; c=m.came(v[1:].float()-v[:-1].float()); live=(v[1:]-v[:-1]).detach().norm(dim=2)>.5; t=torch.arange(T,device=y.device)[:,None]; F_=[]; ok=[]
    for k in range(K+1):
        u=W if k==0 else W.gather(0,(t-torch.randint(1,41,W.shape,device=y.device)).clamp(min=0))
        z=m.about(Y,u,tr) if tr is not None else m.about(Y,u); F_.append((m.coming(z[:-1])*c).sum(2)); ok.append((u!=D)&((u!=W)|(k==0)))
    a=torch.stack(F_,2)*m.sure.clamp(max=4.6).exp(); o=torch.stack(ok,2)[:-1]; go=(o[...,0]&(o[...,1:].any(2))&live)[8:,:hands]; a=a.masked_fill(~o,-1e4)[8:,:hands][go]; n=o[8:,:hands][go].sum(1).float()
    return F.cross_entropy(a,torch.zeros(len(a),dtype=torch.long,device=a.device)),torch.stack([(a.argmax(1)==0).float().mean(),(1/n).mean()])
def mine_fair(m,y,v,d,five,tr):
    """The same question asked fairly (23:30).  Before, the wrong answers were drawn from its recent movements, and it learnt to tell the new one by how long ago it was last made, not by what it does (.62 there, .316 against a blind .299 when asked like this).  Now it chooses among all the movements this body has, rest and the one it was holding left out; the hand draws them evenly, so nothing but what came can tell."""
    B=five.shape[1]; c=m.came(v[1:].float()-v[:-1].float())[:,:B]; live=((v[1:]-v[:-1]).detach().norm(dim=2)>.5)[:,:B]; F5=five[1:]; same=(five[1:]==five[:-1]).all(2); L=[]; pad=lambda u:torch.cat([torch.cat([u,u[-1:]]),y.new_full((len(y),y.shape[1]-B),18).long()],1)
    for k in range(1,5): L.append((m.coming(m.about(y,pad(F5[...,k]),tr) if tr is not None else m.about(y,pad(F5[...,k])))[:-1,:B]*c).sum(2))
    F4=F5[...,1:]; ok=F4!=d[:-1,:B,None]; hit=F4==d[1:,:B,None]; go=(hit&ok).any(2)&live&same; a=(torch.stack(L,2)*m.sure.clamp(max=4.6).exp()).masked_fill(~ok,-1e4)[go]; t=hit[go].long().argmax(1)
    return F.cross_entropy(a,t),torch.stack([(a.argmax(1)==t).float().mean(),(1/ok[go].sum(1).float()).mean()])
def gauge(m,y,v,new=None):
    """How much will change, not only which way (12-28).  The lesson above asks for a direction and leaves still looks out, so the child could not foresee "nothing will happen", nor "a lot".  Here the same foreseen change, before its length is thrown away, is held against what came, still looks included.  No new part: a length that was there and never used.  new: looks where the world itself was changed, left out."""
    p=m.alter(y[:-1][...,:m.H]).float(); x=m.turn((v[1:]-v[:-1]).detach().float()/8).float().detach(); s=x.square().sum(2); on=torch.ones_like(s,dtype=torch.bool) if new is None else ~new; s0=s[on].mean()+1e-6; e=((p-x).square().sum(2)/s0+1).sqrt()-1; b=(s/s0+1).sqrt()-1
    return e[on].mean(),1-(p-x).square().sum(2)[on].mean().detach()/s[on].mean()
class ChHanded(Change,Handed):
    def __init__(s): Handed.__init__(s); s.grow()
class ChRecalling(Change,Recalling):
    def __init__(s): Recalling.__init__(s); s.grow()
