"""carry.py FORM N SEED (lead, 12-31): why does the mood not hold a look the eye has left?  A tiny brain (D 144), film2, ONLY questions that need carrying: the eye goes back to where it looked 2 or more looks ago, the view standing as it did.
FORM asis   as brain.py: a cell of the mood knows its place in the eye, and one lone token says where the eye points
     where  every cell is told where IN THE VIEW it stands (middle and width of what it covers, worked out from the eye's own pointing, nothing learnt), in the mood and in the question.  Nothing is moved, nothing is stored
     moved  what is held moves over with the eye, place by place (na's moved.py): a PRICE only, not in any birth unless the founder says so
     both   told and moved
     store  no mood: the question may look at every earlier look of the stretch as it was (a ruler, not a candidate): what could a tiny net win at all
DARK=1 (maker's row): instead of looking back, the eyes shut somewhere in the stretch and she is asked what is there; nothing is handed over; the rival is the last look she saw, read again at the asked place, faded.
Every stretch begins with an empty mood.  Read on the day nobody lived: share of what the present look (read again there, faded) leaves open; own mood, none, another's."""
import sys, os, time, numpy as np; sys.path[:0]=['D:/ATANOR-experiments/newborn']; import torch, torch.nn as nn, torch.nn.functional as F; from brain import Block, Norm, wave, restage, boxes; from moved import corners, follow, carry
FORM,N,SEED=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); dev=os.environ.get('DEV','cuda'); D=144; NE=80; T=15; FD='D:/ATANOR-experiments/newborn/maker/film2/'; WH=FORM in('where','both','store'); MV=FORM in('moved','both'); DARK=int(os.environ.get('DARK',0))
def spots(g):      # B 2 -> B 80 3: where in the view (0..1) each cell looks when the eye points at g, and how wide
    o=[]; k=(torch.arange(4,device=g.device)+.5)/4; row,col=torch.meshgrid(k,k,indexing='ij')
    for r in range(5): a,w=boxes(g,r); o.append(torch.stack([(a[:,:1]+col.flatten()[None]*w)/256,(a[:,1:]+row.flatten()[None]*w)/256,torch.full((len(g),16),r/5,device=g.device)],2))
    return torch.cat(o,1)
class Tiny(nn.Module):
    def __init__(s):
        super().__init__(); s.eye=nn.ModuleList(nn.Linear(48,D) for _ in range(5)); s.st=nn.ModuleList(nn.Linear(96,D) for _ in range(5)); s.gaze=nn.Linear(16,D); s.pos=nn.Parameter(torch.randn(NE+1,D)*.02); s.inner=nn.Parameter(torch.randn(8,D)*.02); s.wh=nn.Linear(4*7+2*2,D); s.ago=nn.Linear(8,D); s.none=nn.Parameter(torch.randn(D)*.02)
        s.enc=nn.ModuleList(Block(D) for _ in range(1)); s.en=Norm(D); s.core=nn.ModuleList(Block(D,True) for _ in range(2)); s.hn,s.sn=Norm(D),Norm(D); s.gu,s.gr=nn.Linear(2*D,D),nn.Linear(2*D,D); s.fore=nn.ModuleList(Block(D,True) for _ in range(2)); s.fn,s.kn=Norm(D),Norm(D); s.when=nn.Linear(8,D); s.see=nn.ModuleList(nn.Linear(D,48) for _ in range(5)); s.stay=nn.Parameter(torch.ones(5,5)*.8); s.usual=nn.Parameter(torch.zeros(NE,48)); nn.init.constant_(s.gu.bias,-1.); [nn.init.zeros_(q) for f in s.see for q in f.parameters()]
    def tag(s,g): z=spots(g); return s.wh(torch.cat([wave(z[...,:2],7),wave(z[...,2:],2)],2)) if WH else 0.
    def sense(s,x,g,shut=None):
        e=torch.cat([f(x[:,16*i:16*i+16]*2-1) for i,f in enumerate(s.eye)],1); e=e if shut is None else torch.where(shut[:,None,None],s.none.to(e.dtype),e)
        z=torch.cat([e+s.tag(g),s.gaze(wave(g,4))[:,None]],1)+s.pos
        for b in s.enc: z=b(z)
        return s.en(z)
    def live(s,x,m,g0,g):      # g0: where the eye pointed when the mood was last touched
        x=torch.cat([x,s.inner.expand(len(x),-1,-1)],1); y=s.sn(m); z=torch.cat([x,y],2); r,u=s.gr(z).sigmoid(),s.gu(z).sigmoid(); y=r*y; h=x
        if WH: h=torch.cat([h[:,:NE]+s.tag(g),h[:,NE:]],1); y=torch.cat([y[:,:NE]+s.tag(g0),y[:,NE:]],1)
        for b in s.core: h=b(h,y)
        return (1-u)*m+u*s.hn(h)
    def draw(s,m,g,q,j,xt,was,dark=False):      # m: what may be asked (already tagged, if tags are used)
        base=restage(xt,g,q)*2-1; w0=(base-(was*2-1))*4; st=s.stay.t()[j].repeat_interleave(16,1)[...,None]
        if dark: base,w0,st=base*0,w0*0,st*0
        z=torch.cat([f(torch.cat([base,w0],2)[:,16*i:16*i+16]) for i,f in enumerate(s.st)],1)+s.pos[:NE]+s.gaze(wave(q,4))[:,None]+s.when(wave(j[:,None].float()/5,4))[:,None]+s.tag(q); y=torch.cat([m,s.gaze(wave(g,4))[:,None]],1)
        for b in s.fore: z=b(z,y)
        z=s.fn(z); return (torch.cat([f(z[:,16*i:16*i+16]) for i,f in enumerate(s.see)],1)+s.usual+(base-s.usual)*st+1)/2
F_={}
def film(i,h=''):
    if h not in F_: F_[h]={k:np.load(f'{FD}{h}{k}.npy',mmap_mode='r') for k in (('x','g','c','j','t','q','y','ok') if DARK else ('x','g','c','b_j','b_s','b_t','b_q','b_y','b_ok'))}
    z={k:torch.from_numpy(np.array(v[i][...,:48] if k=='x' else v[i])).to(dev) for k,v in F_[h].items()}; 
    if DARK:      # eight ordinary questions, and for every life the look after which its eyes are shut
        B=z['x'].shape[1-1]; u=torch.Generator().manual_seed(i) if h else None; shut=torch.randint(2,11,(B,),generator=u).to(dev); n=torch.nonzero(z['t']>=3)[:,0]; n=n[torch.randperm(len(n),generator=u).to(dev)][:8]; t=z['t'][n].long()[:,None].expand(-1,B); w=z['ok'][n]&(t>shut)&(t<=shut+10)
        cum=z['c'].long().cumsum(1); w=w&(cum[torch.arange(B,device=dev)[None],t]==cum[torch.arange(B,device=dev),shut][None]); return z['x'].float()/255,z['g'],z['c'],z['j'][n].long(),shut[None].expand(len(n),-1),t,z['q'][n],z['y'][n],w
    return z['x'].float()/255,z['g'],z['c'],z['b_j'].long(),z['b_s'].long(),z['b_t'].long(),z['b_q'],z['b_y'],z['b_ok']
def walk(m,x,g,s):
    B=len(x); z=m.sense(x.flatten(0,1),g.flatten(0,1),(torch.arange(T,device=dev)[None]>s[0][:,None]).flatten() if DARK else None).view(B,T,-1,D)
    if FORM=='store': return z[:,:,:NE]
    h=torch.zeros(B,NE+1+8,D,device=dev); o=[]; at=corners(g[:,0]); m.at=[]
    for t in range(T):
        if MV: n=follow(at,corners(g[:,t])); h=torch.cat([carry(h[:,:NE],at,n),h[:,NE:]],1); at=n; m.at.append(at)
        h=m.live(z[:,t],h,g[:,t if MV else max(t-1,0)],g[:,t]); o.append(h)
    m.at=torch.stack(m.at,1) if MV else None; return torch.stack(o,1)
def ask(m,M,x,g,c,j,s,t,q,arm='own'):      # one handful: H lives-questions flattened; M B T P D
    H,B=t.shape; li=torch.arange(B,device=dev).repeat(H); t,q,j=t.flatten(),q.flatten(0,1),j.repeat_interleave(B); who=li if arm!='other' else (li+1)%B; p=(t-1).clamp(min=0); xt,gt=x[li,t],g[li,t]; b=restage(xt,gt,q); was=torch.where(c[li,t][:,None,None],b,restage(x[li,p],g[li,p],q))
    if FORM=='store':
        K=M.shape[1]; k=M[who].clone(); tg=torch.stack([m.tag(g[:,n]) for n in range(T)],1)[who]; ago=(t[:,None]-torch.arange(T,device=dev)[None]).clamp(min=0); live=(torch.arange(T,device=dev)[None]<=t[:,None])[...,None,None]; k=((k+tg+m.ago(wave(ago[...,None].float()/15,4))[:,:,None])*live)[:,:,:32+16].flatten(1,2)      # the three sharpest rings of every look
        k=m.kn(k)*(live.expand(-1,-1,48,-1).flatten(1,2))
    else:
        k=m.kn(M[who,t]); e=k[:,:NE]
        if MV: e=carry(e,m.at[who,t],follow(m.at[who,t],corners(q)))      # handed over at the asked place
        k=torch.cat([e+m.tag(q if MV else g[who,t]),k[:,NE:]],1)
    if DARK: sh=s.flatten(); b=restage(x[li,sh],g[li,sh],q)      # the rival: the last look seen
    return m.draw(k*0 if arm=='none' else k,gt,q,j,xt,was,bool(DARK)),b,li
def share(b,y,P,l):
    w=lambda z:z.reshape(len(z),5,-1); me=y.mean(0); b,y=w(b-me),w(y-me); n=int(l.max())+1; s=lambda q:torch.zeros(n,5,device=dev,dtype=torch.float64).index_add_(0,l,q.sum(2).double()); by,bb,yy=s(b*y),s(b*b),s(y*y); e=torch.stack([s((w(p-me)-y)**2) for p in P]); f=lambda k:1-e[:,k].sum(1)/(yy[k].sum(0)-by[k].sum(0)**2/bb[k].sum(0)); al=torch.arange(n,device=dev); return f(al),torch.stack([f(al[al!=i]) for i in range(n)])
@torch.no_grad()
def read(m,h,which):
    m.eval(); o=[]
    for i in which:
        x,g,c,j,s,t,q,y,w=film(i,h)
        with torch.autocast(dev,torch.bfloat16):
            M=walk(m,x,g,s); P=[]
            for arm in ('own','none','other'): a,b,li=ask(m,M,x,g,c,j,s,t,q,arm); P.append(a.float())
        w=w.flatten(); o.append((b[w],(y.flatten(0,1).float()/255)[w],torch.stack(P)[:,w],li[w]))
    b,y,P,l=torch.cat([q[0] for q in o]),torch.cat([q[1] for q in o]),torch.cat([q[2] for q in o],1),torch.cat([q[3] for q in o]); R,J=share(b,y,P,l); a,ja=R.mean(1),J.mean(2); n=len(ja); d=lambda v:float((((v-v.mean(0))**2).sum(0)*(n-1)/n).sqrt()); m.train()
    return 'own '+' '.join('%.2f'%v for v in R[0].tolist())+f' = {a[0]:+.3f} ({d(ja[:,0]):.3f}) ; the mood is worth {a[0]-a[1]:+.3f} ({d(ja[:,0]-ja[:,1]):.3f}) ; own against another\'s {a[0]-a[2]:+.3f} ({d(ja[:,0]-ja[:,2]):.3f})'
if __name__=='__main__':
    torch.manual_seed(SEED); m=Tiny().to(dev); P=list(m.named_parameters()); quick={'stay','usual'}; print('FORM',FORM,'eyes shut' if DARK else 'looking back',N,SEED,f'{sum(p.numel() for _,p in P)/1e6:.2f} M links',flush=True); r=np.random.default_rng(SEED)
    opt=torch.optim.AdamW([{'params':[p for n,p in P if p.ndim>1 and n not in quick],'weight_decay':.02},{'params':[p for n,p in P if p.ndim<2],'weight_decay':0},{'params':[p for n,p in P if n in quick],'weight_decay':0,'k':3}],lr=1e-3,betas=(.9,.98)); t0=time.time(); A=[]
    for u in range(N):
        lr=1e-3*min(1,(u+1)/50)*min(1,(N-u)/(N*.3)); [z.update(lr=lr*z.get('k',1)) for z in opt.param_groups]; x,g,c,j,s,t,q,y,w=film(int(r.integers(180)))
        with torch.autocast(dev,torch.bfloat16): M=walk(m,x,g,s); p,b,_=ask(m,M,x,g,c,j,s,t,q)
        w=w.flatten().float(); y=y.flatten(0,1).float()/255; e=((p.float()-y)**2).view(len(p),5,-1).mean(2); lf=(((y-(y*w[:,None,None]).sum(0)/w.sum())**2 if DARK else (b-y)**2)).view(len(p),5,-1).mean(2); lf=(lf*w[:,None]).sum(0)/w.sum(); l=((e/lf).mean(1)*w).sum()/w.sum(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); A.append(l.item())
        if u+1 in (100,300,600,1000,1500,2500,4000) or u+1==N: print(f'{u+1:5d} {time.time()-t0:4.0f}s open {np.mean(A[-100:]):.3f} | held day: {read(m,"held_",range(20))}',flush=True)
    print('film it has lived:',read(m,'',range(0,180,12)),f'| GB {torch.cuda.max_memory_allocated()/1e9 if dev=="cuda" else 0:.1f}',flush=True); sys.stdout.flush(); os._exit(0)
