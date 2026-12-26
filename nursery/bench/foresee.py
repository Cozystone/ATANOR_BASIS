"""A night that learns by foreseeing (12-27).  As nightprice.py, but the night can learn in three ways:
WAY=food    as in rearing: food moves the choosing (PPO), and the feeling after an act is foreseen
WAY=guess   nothing moves the choosing directly: only the feeling after the act done is foreseen, gone through EP times
WAY=none    no night
Read in two ways: how it CHOOSES (as it lives) and what it KNOWS (the thing whose foreseen feeling is best).  C E S are never lived here.
python tmp/foresee.py KIND PER KEEP EP LR TOTAL FILE..      env WAY, OLD=1 old rooms of CHILD among what is gone through, CHILD=letters lived before"""
import sys, os; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y
E,J,I,DEV,A=Y.E,Y.J,Y.I,Y.DEV,Y.A; OP=1901858568; WAY=os.environ.get('WAY','guess'); CHILD=os.environ.get('CHILD','yIL892ADGHKNPRJm'); REH=os.environ.get('OLD')=='1'; f=lambda x:' '.join('%.2f'%v for v in x)
@torch.no_grad()
def read(p,room,n,seed):
    """share right where asked: by its choosing, by its foreseen feeling (what it knows while living by its own choosing), and touches a look"""
    M=len(p['where']); N=M*n; g=torch.Generator(device=DEV).manual_seed(seed); w=I.WORLDS[room](N,g,True); w.floor=.2; w.harm=1.; w.room=room; w.wide=n; V=lambda x:x.view(M,n,*x.shape[1:]).float(); st=J.fresh(M,n,opts=OP); felt=torch.zeros(N,17,device=DEV); c=k=q=0.
    for t in range(J.L):
        w.sense(); al=w.alive.float(); snd=w.sound if torch.is_tensor(w.sound) else torch.zeros(N,8,device=DEV); lamp=w.lamp if torch.is_tensor(w.lamp) else torch.zeros(N,device=DEV); look=w.look.clone(); lg,_,fo,st=J.beat(p,V(look),V(w.store),V(lamp),V(snd),V(felt),st,OP); a=lg.reshape(N,A).argmax(1); b=fo.reshape(N,A).argmax(1)
        best=w.best.clone(); r,e,ok,pr,_=w.step(a); led=getattr(w,'wire',None); eb=b if led is None else led[torch.arange(N,device=DEV),b]; c=c+V(ok&pr).sum(1); k=k+V((eb==best)&pr).sum(1); q=q+V(pr).sum(1); felt=J.felt_of(look,e,a,w.savour if hasattr(w,'savour') else r,al)
    return c/q.clamp(min=1),k/q.clamp(min=1)
if __name__=='__main__':
    KIND,PER,KEEP,EP,LR,TOT,F=ARG[0],int(ARG[1]),int(ARG[2]),int(ARG[3]),float(ARG[4]),int(ARG[5]),ARG[6:]; assert not set(KIND)&set('CES'); M=len(F); th=E.load(F); opt=E.Adam(th); opts=torch.full((M,),OP,dtype=torch.int32,device=DEV); g=torch.Generator(device=DEV).manual_seed(7); torch.manual_seed(7)
    def exam():
        with torch.no_grad(): a=Y.lives(E.named(th),[(KIND,400)]+[(k,150) for k in CHILD],OP,424242,True,floors=(.2,)); return a[KIND][0],torch.stack([a[k][0] for k in CHILD])
    def night(Zs):
        if WAY=='none': return
        if WAY=='food': return E.learn_many(th,opt,Zs,g,opts=opts,gams=[.95]*len(Zs),lr=LR,epochs=EP,parts=4,cuts=[1]*len(Zs))
        ks=[]
        for X,a,LP,VV,R,mk,_,hand,DT,FE in Zs: last=torch.zeros(*a.shape,E.XL,device=DEV); EL,EW=E.gone(DT,opts); ks.append((X,a,LP,torch.zeros_like(R),E.gae(R,VV,mk,.95,.95,DT)+VV,FE,mk,hand,last,EL,EW))
        for _ in range(EP):
            qs=[torch.randperm(z[1].shape[2],generator=g,device=DEV).chunk(4) for z in ks]
            for j in range(min(map(len,qs))): c=sum((z[6].index_select(2,q[j])&1).sum((1,2)).float() for z,q in zip(ks,qs)); opt.step(th,sum(E.push(th,*[x.index_select(2,q[j]) for x in z],opts,cnt=c) for z,q in zip(ks,qs)),LR)
    cat=lambda a,b:tuple(None if x is None else torch.cat([x,y],2)[:,:,-KEEP:].contiguous() for x,y in zip(a,b)); n0,o0=exam(); c,k=read(E.named(th),KIND,2000,424243); print(f'{WAY} | kind {KIND} | {PER} rooms a day, last {KEEP} gone through {EP} times, lr {LR}, old rooms {REH} | start: exam {f(n0)} chooses {f(c)} knows {f(k)} | childhood {f(o0.mean(0))}',flush=True); buf=old=None; lived=0; marks=[TOT//8,TOT//4,TOT//2,TOT]
    while lived<TOT:
        with torch.no_grad():
            Z=Y.lives(E.named(th),[(KIND,PER)],OP,99000000+lived,act=True,floors=(0.,.2),harm=1.,rec=True)[1]; buf=Z if buf is None else cat(buf,Z); lived+=PER
            if REH: n=len(CHILD); q=[(k_,max(1,PER//n)) for k_ in CHILD]; Zo=Y.lives(E.named(th),q,OP,98000000+lived,act=True,floors=(0.,.2),harm=1.,rec=True)[1]; old=Zo if old is None else cat(old,Zo)
        night([buf]+([old] if REH else []))
        while marks and lived>=marks[0]:
            n,o=exam(); c,k=read(E.named(th),KIND,2000,424243); print(f'   {lived:5d} new rooms | chooses {f(c)} mean {float(c.mean()):.2f} | knows {f(k)} mean {float(k.mean()):.2f} | childhood {f(o.mean(0))} kept {[int((o[:,m]>=o0[:,m]-.05).sum()) for m in range(M)]} | broken {opt.bad.int().tolist()}',flush=True); marks.pop(0)
