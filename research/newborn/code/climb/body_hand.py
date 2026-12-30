"""The hand of the body, learnt by living by wishes.  Same law as body_try.py: which later look of MY life belongs to this moment and this doing.  No points.
A wish: the board before it with ONE post otherwise than it is, which one by lot (it is not told which can be had).  Held until it is so, or HOLD looks long ; then the next one.  A doing: out of CAND doings it has done the ones that fit best, shaken a little, again the best (no part, only looking about).  Stirring fades from 1 to NOTHING within the first three tenths of the life and stays off (as the founder allowed it ; h1 to h4 kept .15 of it, against that).
WHOLE=1: what is asked for in the lesson is a later look with parts of it left out by lot: the board as it stands, or where her own hands are, or both.  So every moment teaches, not only those at which a post moves.  In a wish the hands are left out: she wishes for the board, how is hers.
LOOKS: a life is measured by what it lived and not by the clock (so two births on a busy card are alike) ; MINUTES is then the most it may take.  NODO=1, the twin: in the lesson every doing is another moment's ; all else the same.  It can learn how boards go by themselves, never what her doing did.
python body_hand.py NAME MINUTES      env N HOLD CAND GAM LAW SEED DEV"""
import sys,time,math,os,json,numpy as np,torch,torch.nn as nn,torch.nn.functional as F; import body_place as B
E=lambda k,d: type(d)(os.environ.get(k,d)); NAME,MIN=sys.argv[1],float(sys.argv[2]); dev=E('DEV','cuda'); SEED,N,HOLD,CAND,GAM,MEM,ROLL,K,THR=E('SEED',0),E('N',384),E('HOLD',50),E('CAND',128),E('GAM',.93),E('MEM',3000),E('ROLL',10),E('K',10),E('THR',14); WHOLE,NODO,LOOKS=E('WHOLE',0),E('NODO',0),E('LOOKS',0); torch.manual_seed(SEED); G=np.random.default_rng(SEED+3)
class Res(nn.Module):
    def __init__(s,h): super().__init__(); s.n=nn.LayerNorm(h); s.a=nn.Linear(h,2*h); s.b=nn.Linear(2*h,h); nn.init.zeros_(s.b.weight)
    def forward(s,x): return x+s.b(F.silu(s.a(s.n(x))))
class Net(nn.Module):
    def __init__(s,D,A,G,h=E('H',512),e=64): super().__init__(); s.a=nn.Sequential(nn.Linear(D+A,h),Res(h),Res(h),Res(h),nn.LayerNorm(h),nn.Linear(h,e)); s.g=nn.Sequential(nn.Linear(G,h),Res(h),Res(h),nn.LayerNorm(h),nn.Linear(h,e)); s.k=nn.Parameter(torch.zeros(())); s.register_buffer('mean',torch.zeros(D)); s.register_buffer('std',torch.ones(D))
    def do(s,x,a): return s.a(torch.cat([(x-s.mean)/s.std,a],-1))
    def forward(s,x,a,g): return -torch.cdist(s.do(x,a),s.g(g))*s.k.exp()
class Wisher:
    """lives with a wish ; serves both the living and the ruler"""
    def __init__(s,p,net,pool,stir,kind='lot',seed=0): s.p,s.net,s.pool,s.kind=p,net,pool,kind; p.stir=stir; s.g=np.random.default_rng(seed); s.left=np.zeros(p.n,int); s.w=np.zeros((p.n,B.K),int); s.on=np.full(p.n,-1); s.got=s.tried=0
    def wish(s,h):
        p=s.p; b=h.reshape(p.n,B.K,6); st=(b[...,4]>0).astype(int); there=p.here_.reshape(p.n,-1); on=p.on.reshape(-1); hit=((st==s.w)|~there).all(1)&(s.on==on)&(s.left>0); s.got+=int(hit.sum()); s.left-=1; new=hit|(s.left<=0)|(s.on!=on); s.tried+=int(new.sum())
        if s.kind=='next': f=np.minimum(p.far(),p.links-1).reshape(-1); s.w=np.where(p.rank.reshape(p.n,-1)<=f[:,None],1,st); s.left[:]=9
        elif s.kind=='other':      # as many posts, but the last one, which cannot be had yet, or, where there is none, the shut board
            r=p.rank.reshape(p.n,-1); f=p.far().reshape(-1); s.w=np.where(r==p.links.reshape(-1)[:,None]-1,1,0)*(p.links.reshape(-1)-f>1)[:,None]; s.left[:]=9
        elif new.any():
            q=np.where(there,s.g.random(there.shape),-1).argmax(1); w=st.copy(); w[np.arange(p.n),q]^=1; s.w[new]=w[new]; s.left[new]=HOLD; s.on[new]=on[new]
        g=b.copy(); g[...,4]=np.where(there,s.w*2-1,0); return g.reshape(p.n,-1).astype(np.float32)
    @torch.no_grad()
    def act(s,x,h):
        n=s.p.n; w=torch.from_numpy(s.wish(h)).to(dev); g=s.net.g(torch.cat([w,torch.zeros(n,6,device=dev),w.new_tensor([[1.,0.]]).expand(n,2)],1) if WHOLE else w); z=torch.from_numpy(x).to(dev); a=s.pool(CAND)[None].expand(n,-1,-1); i=torch.arange(n,device=dev)[:,None]
        for r in range(3):
            v=-(s.net.do(z[:,None].expand(-1,a.shape[1],-1),a)-g[:,None]).norm(dim=-1); top=v.topk(8,1)[1]; best=a[i,top]
            if r<2: a=torch.cat([best,(best.repeat(1,CAND//16,1)+torch.randn(n,8*(CAND//16),a.shape[2],device=dev)*(.3/(r+1))).clamp(-1,1)],1)
        return best[:,0].cpu().numpy()
def ruler(net,pool,kind,stir=0.,n=E('RB',256),T=E('RT',600),met=True):      # RB, RT: bodies and looks, made small only to try the code
    """next post opened a minute of life, boards done a minute, mean board at the end"""
    p=B.BodyPlace(n,seed=SEED+50,stir=1.,threads=THR,law=bool(E('LAW',1)),own=bool(E('EACH',0))); p.seed=SEED if met else SEED+50; p.B={}; p.reset(); [p.act(np.zeros((n,p.acts))) for _ in range(60)]; W=None if kind=='dice' else Wisher(p,net,pool,stir,kind); o=p.far().copy(); x=p.look(); c=b=0
    for t in range(T): x=p.act(np.zeros((n,p.acts)) if W is None else W.act(x,p.here())); f=p.far(); u=p.turned.reshape(f.shape); c+=((f>o)|u).sum(); b+=u.sum(); o=f.copy()
    p.ex.close(); return f'{kind}{"" if met else " (boards never met)"}: next post {c/(n*T/300):.2f}, boards {b/(n*T/300):.2f} a minute, mean board {p.on.mean():.1f}, highest {p.top.max()}'
if __name__=='__main__':
    p=B.BodyPlace(N,seed=SEED,stir=1.,threads=THR,law=bool(E('LAW',1)),own=bool(E('EACH',0))); x=p.look(); D,A,O=x.shape[1],p.acts,B.K*6; HD=p.parts['hands']; net=Net(D,A,O+8*(WHOLE>0)).to(dev); opt=torch.optim.AdamW(net.parameters(),E('LR',5e-4),weight_decay=1e-3); X=torch.zeros(N,MEM,D,dtype=torch.half); AC=torch.zeros(N,MEM,A,dtype=torch.half); Hh=torch.zeros(N,MEM,O,dtype=torch.half); X,AC,Hh=X.to(dev),AC.to(dev),Hh.to(dev); t=u=0; t0=time.time(); C=16; WIN=E('WIN',0);      # WIN: the 16 moments that are held against each other lie within so many looks of one another, somewhere in the whole life (0: anywhere)
    L_=E('LIVES',64); eye=torch.arange(C,device=dev).repeat(L_); say=lambda *a: print(time.strftime('%H:%M:%S'),*a,flush=True)
    pool=lambda c: AC[torch.randint(N,(c,),device=dev),torch.randint(max(1,min(t,MEM)),(c,),device=dev)].float(); W=Wisher(p,net,pool,1.,'lot',SEED); say('HAND',sys.argv,f'{sum(q.numel() for q in net.parameters())/1e6:.1f} M links, {N} lives, look {D}, doing {A}'); mark=time.time(); o=p.far().copy(); c=b=0; t1=0; say('  ruler, before anything:',ruler(net,pool,'dice'),'|',ruler(net,pool,'dice',met=False))
    t0=time.time()
    past=lambda: t/LOOKS if LOOKS else (time.time()-t0)/(MIN*60); due=1/E('READS',4)
    while past()<1:
        for _ in range(ROLL):
            h=p.here(); m=t%MEM; X[:,m]=torch.from_numpy(x).to(dev).half(); Hh[:,m]=torch.from_numpy(h).to(dev).half(); p.stir=max(0.,1-past()/.3) if t>=300 else 1.; x=p.act(W.act(x,h)*(t>=300)); AC[:,m]=torch.from_numpy(p.did).to(dev).half(); t+=1; f=p.far(); q=p.turned.reshape(f.shape); c+=((f>o)|q).sum(); b+=q.sum(); o=f.copy()
        if t<200: continue
        if u==0: net.mean.copy_(X[:,:t].float().mean((0,1))); net.std.copy_(X[:,:t].float().std((0,1))+.05)
        full=min(t,MEM)
        for _ in range(K):
            n=torch.randint(N,(L_,1),device=dev); back=(1+torch.empty(L_,C,device=dev).exponential_(-math.log(GAM)).long()).clamp(max=60); wide=min(WIN or full,full)-62; k=t-1-back-(torch.rand(L_,1,device=dev)*(full-62-wide)).long()-(torch.rand(L_,C,device=dev)*wide).long(); k,j=k%MEM,(k+back)%MEM; g=Hh[n,j].float()
            if WHOLE: lot=torch.rand(L_,1,1,device=dev); mb,mh=(lot<.67).float(),(lot>.33).float(); y=X[n,j][...,HD].float(); g=torch.cat([g*mb,(y-net.mean[HD])/net.std[HD]*mh,mb.expand(-1,C,1),mh.expand(-1,C,1)],-1)
            f=net(X[n,k].float(),(AC[n,k] if not NODO else AC[torch.randint(N,k.shape,device=dev),torch.randint(full,k.shape,device=dev)]).float(),g); f=f.masked_fill((torch.cdist(g,g)<.1)&~torch.eye(C,dtype=torch.bool,device=dev),-1e4); L=(F.cross_entropy(f.flatten(0,1),eye)+F.cross_entropy(f.transpose(1,2).flatten(0,1),eye))/2; opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); u+=1
        if time.time()-mark>60: M=N*(t-t1)/300; say(f'{t/18000:.2f} h a body, {N*t/18000:.0f} h in all, {u} mends | stirring {p.stir:.2f} | wished and got {W.got/max(1,W.tried):.2f} | next post {c/M:.2f}, boards {b/M:.2f} a minute, mean board {p.on.mean():.1f}, highest {p.top.max()} | loss {float(L.detach()):.2f}'); W.got=W.tried=0; mark=time.time(); c=b=0; t1=t
        if past()>=due or past()>=1: due+=1/E('READS',4); a=time.time(); say('  RULER, learning off, no stirring |',' | '.join(ruler(net,pool,z,0.,met=m) for z,m in (('next',True),('next',False),('other',False)))); t0+=time.time()-a; mark+=time.time()-a
    torch.save(dict(net=net.state_dict(),pool=AC[:,:min(t,MEM):37].half().cpu(),argv=sys.argv,t=t),f'hand_{NAME}.pt'); say('END broken',p.broken)
