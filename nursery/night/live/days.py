"""(12-30, night/live/days.py: bench/days.py as it was, but the waking child has no notebooks; its files lie here.)
One uncut life by day and night (12-27).  Copies of one child, each living its own days: a day is DAY looks (seconds) of visits, half in fields new every time (@ and +), half in rooms of the kinds of its childhood.  Belly, memory and notebooks go on from place to place and from day to day; nothing is lived again from the start.
Someone feeds it when the belly falls under .2 (a parent), so the life is never cut.  At night the notebooks are closed (books.sleep), and with WAY=food or guess the day just lived is gone through EP times and the child's own weights are changed by it; nothing of earlier days is kept for that.  A dream begins with an empty memory, so what the brain would have thought then is worked out anew.
WAY=none: no change of weights.  FULL=1: the belly is full all day (what a thing does to the body is still tasted), so food can move no choice.
python bench/days.py TAG DAYS DAY COPIES LR EP DICE FILE        exam every night on brains with nothing in memory: fields and workshop never seen, childhood kinds, z and x never lived"""
import sys, os, time; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y
E,J,I,DEV,A=Y.E,Y.J,Y.I,Y.DEV,Y.A; TAG,DAYS,DAY,M,LR,EP,DICE,FILE=ARG[0],int(ARG[1]),int(ARG[2]),int(ARG[3]),float(ARG[4]),int(ARG[5]),int(ARG[6]),ARG[7]; WAY,FULL=os.environ.get('WAY','food'),os.environ.get('FULL')=='1'
OP=1901858568; CHILD='yIL892ADGHKNPRJm'; plain=(J.fresh,J.beat); f=lambda x:' '.join('%.2f'%float(v) for v in x); torch.manual_seed(DICE)
th=E.load([FILE]*M); opt=E.Adam(th); LRS=os.environ.get('LRS'); LR=torch.tensor([float(x) for x in LRS.split(',')],device=DEV)[:,None] if LRS else LR; KEEP=int(os.environ.get('KEEP',1)); PAST=[]      # KEEP: how many days back a night can still go through (1: only the day just lived); LRS: one rate a copy, for searching
opts=torch.full((M,),OP,dtype=torch.int32,device=DEV); g=torch.Generator(device=DEV).manual_seed(DICE)
HOLDS=os.environ.get('HOLDS'); HOLD=torch.tensor([float(x) for x in HOLDS.split(',')],device=DEV)[:,None] if HOLDS else None      # one number a copy: how firmly the wires that its old skills lean on are held at night (12-27)
class Held(E.Adam):
    """a wire is drawn back to where it was at dusk after every push, the harder the more its choosing in the rooms of childhood lived these days leant on it (the squared push of its own choices, kept from night to night and fading by a tenth)"""
    lean=dusk=None
    def step(s,th,g,lr): super().step(th,g,lr); s.dusk is not None and th.sub_((1-(-HOLD*s.lean/s.lean.mean(1,keepdim=True)).exp())*(th-s.dusk))
if HOLDS: opt=Held(th)
def weigh(Z,gm):
    X,a,LP,VV,R,mk,_,hand,DT,FE=Z; EL,EW=E.gone(DT,opts); last=torch.zeros(*a.shape,E.XL,device=DEV); f_=torch.zeros_like(th); n=a.shape[2]; c=torch.ones(M,device=DEV)
    for h in torch.randperm(n,generator=g,device=DEV).split(8)[:48]: f_+=E.push(th,*[x.index_select(2,h) for x in (X,a,LP,torch.randn_like(R),VV,FE,mk,hand,last,EL,EW)],opts,cnt=c)**2
    opt.lean=f_ if opt.lean is None else .9*opt.lean+f_; opt.dusk=th.clone()
def exam():
    with torch.no_grad():
        p=E.named(th); a=Y.lives(p,[('@',400),('+',400)],OP,515001,True,T=256); b=Y.lives(p,[(k,150) for k in CHILD]+[('z',400),('x',400)],OP,515002,True,floors=(.2,)); o=torch.stack([b[k][0] for k in CHILD])
    return a['@'][1],a['+'][1],o.mean(0),b['z'][0],b['x'][0],o
LINE=os.environ.get('LINE')=='1'; WARM,LEN=int(os.environ.get('WARM',128)),256      # LINE=1 (12-27, after the self-review): the night goes through the day in the order it was lived, in stretches that run on through the doors
def pieces(ls):
    """the day as stretches of WARM+LEN looks.  In the first WARM the mind only gets back to where it was; it learns from the LEN after them.  Every look but the first WARM of the day is learnt from once"""
    n=(len(ls[0][1])-WARM)//LEN; at=(torch.arange(n)*LEN)[:,None]+torch.arange(WARM+LEN)
    return [torch.stack([l[j][at.t()] for l in ls]).to(DEV) for j in range(6)]
def day(d):      # every copy lives its day in a process of its own (bench/awake.py), then the days are laid side by side
    import subprocess; W=f'night/live/{TAG}'; os.makedirs(W,exist_ok=True); p=E.named(th); ps=[]
    for m in range(M):
        torch.save({k:v[m].clone().cpu() for k,v in p.items()},f'{W}/brain{m}.pt'); O=f'{W}/day{m}.pt'
        if os.path.exists(O): os.remove(O)
        ps.append(subprocess.Popen([sys.executable,os.environ.get('AWAKE','night/live/awake.py'),f'{W}/brain{m}.pt',f'{W}/state{m}.pt',O,str(DAY),str(d),str(DICE+m*37),'1' if FULL else '0'],stdout=subprocess.DEVNULL))
    assert all(q.wait()==0 for q in ps); out=[torch.load(f'{W}/day{m}.pt',weights_only=False) for m in range(M)]
    for m,o in enumerate(out): torch.save(o['state'],f'{W}/state{m}.pt')
    if LINE: return {'line':pieces([o['line'] for o in out])},{k:[o['ate'][k] for o in out] for k in ('@','+')},[o['fed'] for o in out]
    return {T:[torch.cat([o['rec'][T][j] for o in out],0).to(DEV) for j in range(4)] for T in out[0]['rec']},{k:[o['ate'][k] for o in out] for k in ('@','+')},[o['fed'] for o in out]
@torch.no_grad()
def again(X,a):      # what this brain, with nothing in memory, would think at every look of the day
    p=E.named(th); m,T,n=a.shape; st=plain[0](m,n,opts=OP); L,W=[],[]
    for t in range(T): x=X[:,t]; lg,v,_,st=plain[1](p,x[...,:24].reshape(m,n,3,8),x[...,32],x[...,33],x[...,24:32],x[...,34:],st,OP); L.append(lg.reshape(m,n,A).log_softmax(2).gather(2,a[:,t].long()[...,None])[...,0]); W.append(v.reshape(m,n))
    return torch.stack(L,1),torch.stack(W,1)
def hungry(X,r,s):
    """HUNGRY=1 (12-27): a full day is gone through at night as if it had been lived hungry.  What was met, done and tasted stays as it was; only the belly is another: it starts anywhere between .2 and full and runs by the child's own felt drain (read off its own belly from look to look, where it touched neither end)"""
    was=X[...,32]; now=1-(1-(1-(1-was)**2+r)).clamp(min=0).sqrt(); d=was+s-now; ok=((now>.2005)&((now<.9995)|(s<=0))).float(); mean=(d*ok).sum(1,keepdim=True)/ok.sum(1,keepdim=True).clamp(min=1); d=torch.where(ok>0,d,mean.expand_as(d)); b=.2+.8*torch.rand(r.shape[0],r.shape[2],generator=g,device=DEV); X=X.clone(); R=torch.empty_like(r); W_=lambda b:1-(1-b)**2
    for t in range(r.shape[1]): X[:,t,:,32]=b; n=(b+s[:,t]-d[:,t]).clamp(.2,1); R[:,t]=W_(n)-W_(b); b=n
    return X,R
HUNGRY=os.environ.get('HUNGRY')=='1'
def heard(a,q): m=torch.ones_like(a); (m[:,:WARM].zero_() if len(q)>4 else None); return m      # which looks are learnt from
def night(rec):
    Zs=[]
    for T,q_ in rec.items():
        X,a,r,s=q_[:4]
        if HUNGRY: X,r=hungry(X,r,s)
        lp,v=again(X,a); one=torch.ones_like(r); Zs.append((X.contiguous(),a.contiguous(),lp.contiguous(),v.contiguous(),r.contiguous(),heard(a,q_),None,torch.full_like(a,0|1<<2|2<<4|3<<6),one,s.contiguous()))
    gam={64:.95,256:.90,'line':.95}; gs=[gam[T] for T in rec]; cuts=[max(1,z[1].shape[2]*z[1].shape[1]//4//16384) for z in Zs]
    if HOLDS:
        Z=list(Zs[0 if LINE else list(rec).index(64)])
        if LINE: k=rec['line'][5]; Z[5]=Z[5]*((k!=ord('@'))&(k!=ord('+'))).to(torch.uint8)
        weigh(Z,.95)
    if WAY=='food': return E.learn_many(th,opt,Zs,g,opts=opts,gams=gs,lr=LR,epochs=EP,parts=4,cuts=cuts)
    ks=[]
    for (X,a,LP,VV,R,mk,_,hand,DT,FE),gm in zip(Zs,gs): EL,EW=E.gone(DT,opts); ks.append((X,a,LP,torch.zeros_like(R),E.gae(R,VV,mk,gm,.95,DT)+VV,FE,mk,hand,torch.zeros(*a.shape,E.XL,device=DEV),EL,EW))
    for _ in range(EP):
        qs=[torch.randperm(z[1].shape[2],generator=g,device=DEV).chunk(4) for z in ks]
        for j in range(4):
            c=sum((z[6].index_select(2,q[j])&1).sum((1,2)).float() for z,q in zip(ks,qs)); d=0
            for z,q,cu in zip(ks,qs,cuts):
                for h in q[j].chunk(cu): d=d+E.push(th,*[x.index_select(2,h) for x in z],opts,cnt=c)
            opt.step(th,d,LR)
def tell(d,ate=None,fed=None):
    q=exam(); print(time.strftime('%H:%M'),TAG,'day',d,'| exam, new places: field alive',f(q[0]),'workshop alive',f(q[1]),'| childhood',f(q[2]),'worst',f((q[5]-base[5]).amin(0)) if base else '','| never lived z',f(q[3]),'x',f(q[4]),*([] if ate is None else ['| the day itself, belly in field',f(ate['@']),'workshop',f(ate['+']),'fed by the parent',f(fed)]),'| broken',opt.bad.int().tolist(),flush=True); return q
if __name__=='__main__':
    print(time.strftime('%Y-%m-%d %H:%M'),'START',ARG,'WAY',WAY,'FULL',FULL,flush=True); base=None; base=tell(0)
    import shutil; shutil.rmtree(f'night/live/{TAG}',ignore_errors=True)
    for d in range(1,DAYS+1):
        t0=time.time(); rec,ate,fed=day(d)
        t1=time.time(); PAST.append(rec); PAST[:]=PAST[-KEEP:]; rec={T:[torch.cat([q[T][j] for q in PAST],2) for j in range(len(rec[T]))] for T in rec} if KEEP>1 else rec
        if WAY!='none': night(rec)
        torch.save(dict(brain=[{k:v[m].clone().cpu() for k,v in E.named(th).items()} for m in range(M)]),f'night/live/{TAG}_d{d}.pt'); print('   a day took %.0f s, the night %.0f s'%(t1-t0,time.time()-t1),flush=True); tell(d,ate,fed)
    print('END',TAG)
