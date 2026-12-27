"""Step three, first half (12-28): a wanted moment calls up the movement that leads there.  People expect in strokes of the hand, not in eighths of a second.  The child now foresees what changes if it holds a movement for 1, 4 or 8 looks; one page a movement and stroke keeps by how much that expectation was off (the little brain of cere.py, in one pace); the fair question is asked of every stroke.
To act on a wanted moment nothing is added: it pictures each movement its body has and takes the one whose foreseen change comes nearest (people's movements are thought to be called up by the picture of what they bring).  No reward, no rule for any movement.
Given by the designer: the three strokes, the pace (.04 a look), the organ, that a picture calls up its movement."""
import copy, torch, torch.nn as nn, torch.nn.functional as F; from change import ChRecalling; from brain import Z
ST=(1,4,8); PAST=8; PACE=.04
class Strokes(ChRecalling):
    def __init__(s): super().__init__(); s.far=nn.ModuleList(copy.deepcopy(s.alter) for _ in ST[1:]); s.trust3=nn.Parameter(torch.ones(len(ST)))
    def own(s,z,k=0): return F.normalize((s.alter if k==0 else s.far[k-1])(z[...,:s.H]).float(),dim=-1)
    def start(s,n,dev): S=len(ST); return dict(super().start(n,dev),p=torch.zeros(1,n,19,S,Z,device=dev),vh=torch.zeros(PAST,n,512,device=dev),dh=torch.full((PAST,n),-1,device=dev),qh=torch.zeros(PAST,n,S,Z,device=dev))
    def lay(s,mem,y,v,did):
        r=super().lay(mem,y,v,did); T,B=y.shape[:2]
        with torch.no_grad():
            z=ChRecalling.about(s,torch.cat([mem['y'],y[:-1]]),did,{k:x[:-1] for k,x in r.items() if k in ('k','v','on')}); q=torch.stack([s.own(z,k) for k in range(len(ST))],2); V=torch.cat([mem['vh'],v.float()]); W=torch.cat([mem['dh'],did]); Q=torch.cat([mem['qh'],q]); i=torch.arange(B,device=y.device); E,G=[],[]
            for k,n in enumerate(ST):
                dv=V[PAST:]-V[PAST-n:len(V)-n]; held=torch.ones(T,B,dtype=torch.bool,device=y.device)
                for j in range(1,n): held&=W[PAST-j:len(W)-j]==did
                E.append(s.came(dv)-Q[PAST-n+1:len(Q)-n+1,:,k]); G.append(held&(dv.norm(dim=2)>.5)&(W[PAST-n:len(W)-n]>=0))
            E,G=torch.stack(E,2),torch.stack(G,2); p=mem['p'][-1].float(); P=[]
            for t in range(T): o=p[i,did[t]]; p=p.clone(); p[i,did[t]]=o+PACE*(E[t]-o)*G[t][...,None]; P.append(p)
        r.update(p=torch.stack(P),vh=V[-PAST:],dh=W[-PAST:],qh=Q[-PAST:]); return r
    def keep(s,m): return dict(super().keep(m),p=m['p'][-1:].float(),vh=m['vh'].float(),dh=m['dh'],qh=m['qh'].float())
    def about(s,y,w,m=None):
        z=super().about(y,w,m)
        if m is None: return torch.cat([z.float(),z.new_zeros(*z.shape[:-1],len(ST)*Z).float()],-1)
        i=torch.arange(w.shape[-1],device=w.device); g=m['p'][-1][i,w] if y.ndim==2 else m['p'][-len(y):][torch.arange(len(y),device=w.device)[:,None],i[None],w]; return torch.cat([z.float(),(g*s.trust3[:,None]).flatten(-2).float()],-1)
    def ahead(s,z,j): return super().ahead(z[...,:s.H],j)
    def coming(s,z,k=0): return F.normalize(s.own(z,k)+z[...,s.H+k*Z:s.H+(k+1)*Z],dim=-1)
def held_from(d,n):      # is the movement of look t+1 held through look t+n
    h=torch.ones_like(d[n:],dtype=torch.bool)
    for j in range(2,n+1): h&=d[j:len(d)-n+j]==d[1:len(d)-n+1]
    return h
def lessons(m,y0,v,d,w,five,tr,n=768,give=None):
    """what changes over a stroke, picked among the changes of its own stretch and of the other lives; and, at every fresh stroke, which of this body's movements it was"""
    T,B=y0.shape[:2]; P=five.shape[1]; zw=m.about(y0,w,tr); F5=torch.cat([five[1:],five[-1:]]); pad=lambda u:torch.cat([u,u.new_full((T,B-P),18)],1); Zs=[m.about(y0,pad(F5[...,k]),tr) for k in range(1,5)]; loss=0; info=[]
    if give is not None: give+=[zw,Zs]
    for k,s in enumerate(ST):
        dv=(v[s:]-v[:-s]).detach(); go=(dv.norm(dim=2)>.5)&held_from(d,s); c=m.came(dv); own=m.own(zw[:-s],k); e=m.keen.clamp(max=4.6).exp(); a=torch.einsum('tbz,sbz->tbs',own,c)*e; L=torch.arange(T-s,device=v.device)[:,None].expand(T-s,B); a=a.masked_fill(~(dv.norm(dim=2)>.5).T[None],-1e4); i=go.flatten().nonzero()[:,0]; i=i[torch.randperm(len(i),device=v.device)[:n]]; q=own.flatten(0,1)[i]@c.flatten(0,1)[i].T*e; u=torch.arange(len(i),device=v.device); loss=loss+F.cross_entropy(a[go],L[go])+(F.cross_entropy(q,u)+F.cross_entropy(q.T,u))/2; info.append((a.argmax(2)==L)[:,:P][go[:,:P]].float().mean())
        F4=F5[:-s,:,1:]; prev=d[:-s,:P]; now=d[1:T-s+1,:P]; same=torch.ones(T-s,P,dtype=torch.bool,device=v.device)
        for j in range(1,s+1): same&=(five[j:T-s+j]==five[:T-s]).all(2)
        ok=F4!=prev[...,None]; hit=F4==now[...,None]; g=(hit&ok).any(2)&go[:,:P]&same; A=(torch.stack([(m.coming(z[:-s],k)*c).sum(2)[:,:P] for z in Zs],2)*m.sure.clamp(max=4.6).exp()).masked_fill(~ok,-1e4)[g]; t=hit[g].long().argmax(1); loss=loss+F.cross_entropy(A,t); info.append((A.argmax(1)==t).float().mean())
    return loss,torch.stack(info)
@torch.no_grad()
def wants(m,X,last=240,off=16,k=2,dev='cuda',how='own'):
    """five movements from one moment, each held for sixteen looks; one end is wanted: does it take the movement that leads there?  blind .20
    how: 'plain' nearest foreseen change; 'own' the same, less how near that movement's change usually comes to what happened here lately (its own looks only); 'five' less the mean over the five ends: LEAKS the other ends, which a living child never sees; kept for the record only"""
    was=m.training; m.eval(); R=[]
    for b in range(0,len(X),25):
        o=X[b:b+25]; B=len(o); t=lambda i:torch.from_numpy(__import__('numpy').stack([x[i] for x in o])).to(dev); e,a,d=[t(i).transpose(0,1)[-last:] for i in (0,1,2)]; d=d.long(); five=t(3).long(); fl=t(4)[:,:,:off].flatten(0,1).transpose(0,1); al=t(5)[:,:,:off].flatten(0,1).transpose(0,1)
        with torch.autocast('cuda',torch.bfloat16): v,s=[torch.cat(z) for z in zip(*[m.sense(e[j:j+20],a[j:j+20],e[j-1] if j else None) for j in range(0,last,20)])]; h,_=m.live(v,s,m.fresh(B,dev),did=d); mem=m.start(B,dev)
        with torch.autocast('cuda',torch.bfloat16):
            for j in range(0,last,80): mem=m.lay(m.keep(mem) if j else mem,h[j:j+80],v[j:j+80],d[j:j+80])
        q=torch.stack([m.coming(m.about(h[-1],five[:,j],mem).float(),k) for j in range(5)],1); w=m.sense(fl[-1:],al[-1:],fl[-2] if off>1 else e[-1].repeat_interleave(5,0))[0][0].float().view(B,5,-1)
        S=torch.einsum('bjz,bwz->bwj',q,m.came(w-v[-1].float()[:,None])); n=ST[k]
        if how=='five': S=S-S.mean(1,keepdim=True)
        elif how=='own' and last>n: dv=v[n:].float()-v[:-n].float(); g=(dv.norm(dim=2)>.5).float(); U=torch.einsum('bjz,tbz->tbj',q,m.came(dv)); S=S-((U*g[...,None]).sum(0)/g.sum(0).clamp(min=1)[:,None])[:,None]
        R.append((S.argmax(2)==torch.arange(5,device=dev)).float().flatten())
    m.train(was); return float(torch.cat(R).mean())
