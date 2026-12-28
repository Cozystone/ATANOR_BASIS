"""homes: fewer places than bodies (12-28, late).  The brain is that of `keeps` (longbrain.py), link for link; only what is laid by differs.
 keeps lays a copy by the clock, so a body long away is pushed out by many copies of the bodies since.
 homes has PLACES places.  Each comes to stand for one body.  The living set has a home: the place whose copy foresees best what is felt now.  What the living set held LAG strokes ago is written there, once the strokes since have borne the home out.
 If a blank set foresees better than every place, this is a body not met before: a new place is opened, and the place longest unused is given up.
Given by me: that there are places, how many, the lag, the giving up of the longest unused.  Not given: when the body changes, which body it is, that it is back.
Taught: everything `keeps` was taught, and here again through the places (contents, not the choice of place)."""
import os,torch,torch.nn as nn,torch.nn.functional as F
def build(dev='cuda',**o):
    import longbrain as L; base=type(L.net('keeps',dev='cpu')); g=lambda k,d:type(d)(o.get(k,os.environ.get(k,d)))
    class Homes(base):
        def __init__(s): super().__init__(); s.P,s.lag,s.edge,s.slow=g('PLACES',4),g('LAG',4),g('EDGE',1.),g('SLOW',.8); s.nokeep=bool(os.environ.get('NOKEEP')); s.log=None
        def forward(s,b,d):
            b=b.float()/64; b=torch.cat([b[...,:32]-2,b[...,32:]],-1); p=torch.cat([b[:,:1],b[:,:-1]],1); h=s.ln(s.g(s.i(torch.cat([b,4*(b-p)],-1)))[0][:,7:-1:8]).float(); a=d[:,8::8]; x=torch.cat([b[:,7::8,:16]*4,b[:,7::8,32:]],-1).float(); x=x[:,1:]-x[:,:-1]
            B,T=a.shape; P=s.P; n=torch.arange(B,device=b.device); blank=s.none.expand(B,5,-1).float(); cur=blank; pl=blank[:,None].expand(B,P,5,-1); has=torch.zeros(B,P,dtype=torch.bool,device=b.device); used=torch.arange(P,device=b.device).expand(B,P).clone()-P
            home=torch.full((B,),-1,device=b.device); since=torch.zeros(B,dtype=torch.long,device=b.device); tr=getattr(s,'truth',None); who=torch.full((B,P),-1,device=b.device); Ec=Eb=Sb=h.new_zeros(B); Ep=Sp=h.new_zeros(B,P); past=[]; R=[]; W=[]; Z=[]; j,k=F.softplus(s.wt)+.01; su=F.softplus(s.sure); fa=torch.sigmoid(s.fade)
            for t in range(T):
                m=torch.cat([cur[:,None],blank[:,None],pl],1); E=torch.cat([Ec[:,None],Eb[:,None],Ep],1); le=torch.cat([s.lean[:2],s.lean[2:].expand(P)])[None]-1e4*torch.cat([torch.zeros_like(has[:,:2]),~has|s.nokeep],1)
                c=m[n,:,a[:,t]]; gg,u=s.bend(c).chunk(2,-1); H=h[:,t,None]; y=s.o(H*(1+gg)+u).float(); q=(le-su*E).softmax(1); R.append((q[...,None]*y).sum(1)); e=x[:,t,None]-y; o=j*e[...,:16].square().mean(-1)+k*e[...,16:].square().mean(-1); E=fa*E+o; q=(le-su*E).softmax(1); W.append(q)
                cur=(q[...,None,None]*m).sum(1); ee=(q[...,None]*e).sum(1); c=cur[n,a[:,t]]; v,w=s.w(torch.cat([h[:,t],x[:,t],ee,c],-1)).float().chunk(2,-1); cur=cur.clone(); cur[n,a[:,t]]=c+torch.sigmoid(w)*(v-c); Ec=(q*E).sum(1); Eb=E[:,1]; Ep=E[:,2:]
                Sp=s.slow*Sp+o[:,2:].detach(); Sb=s.slow*Sb+o[:,1].detach(); past=(past+[cur])[-s.lag-1:]
                with torch.no_grad():
                    f=torch.where(has,su*Sp,torch.full_like(Sp,1e9)); best,i=f.min(1); new=(su*Sb+s.edge<best)|~has.any(1); new&=(t>=2)
                    if tr is not None: hit=(who==tr[:,t,None]); new=~hit.any(1); i=hit.float().argmax(1)
                    i=torch.where(new,torch.where(has,used,used-10**6).argmin(1),i); any_=new|has.any(1); moved=any_&((i!=home)|new); since=torch.where(moved,torch.zeros_like(since),since+1); home=torch.where(any_,i,home)
                    used[n[any_],home[any_]]=t
                    if tr is not None: who[n,home]=tr[:,t]
                    write=new|(any_&(since>=s.lag)); on=F.one_hot(home.clamp(min=0),P).bool()&write[:,None]; has=has|on
                src=torch.where(new[:,None,None],cur,past[0]); pl=torch.where(on[...,None,None],src[:,None],pl); nw=F.one_hot(home.clamp(min=0),P).bool()&new[:,None]; Ep=torch.where(nw,Ec[:,None],Ep); Sp=torch.where(nw,torch.zeros_like(Sp)+(Sb*.5)[:,None],Sp); Z.append(torch.where(new,home+P,home))
            s.log=torch.stack(Z,1); s.watch=torch.stack(W,1).detach(); return torch.stack(R,1)
    return Homes().to(dev)
def says(name,B,D,dev='cuda',tell=False,truth=None,**o):
    import longbrain as L; m=build(dev,**o); m.load_state_dict(torch.load(L.O+f'long_{name}.pt',weights_only=True,map_location=dev)); m.eval(); P=[]; Z=[]; g=torch.Generator().manual_seed(1)
    with torch.no_grad():
        for i in range(0,len(B),100):
            b,d=torch.from_numpy(B[i:i+100]).to(dev),torch.from_numpy(D[i:i+100]).to(dev).long(); p=0; m.truth=None if truth is None else torch.from_numpy(truth[i:i+100]).to(dev).long()
            for _ in range(4): q=torch.argsort(torch.rand(len(d),5,generator=g),1).to(dev); p=p+m(b,q.gather(1,d))[...,16:].sum(-1)/4*64
            P.append(p.cpu()); Z.append(m.log.cpu())
    P=torch.cat(P).numpy(); return (P,torch.cat(Z).numpy()) if tell else P
