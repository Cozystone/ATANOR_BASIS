"""The price of a night: a grown brain lives PER rooms (64 looks each) of a kind it was never reared in, then sleeps: the last KEEP rooms it lived are gone through again EP times and its own weights are changed by them (the same learning as in rearing: food only, plus the feeling after an act).
OLD=1: of what is gone through, half are rooms of the kinds of its childhood, lived again the same day (counted in the lives).
python tmp/nightprice.py KIND PER KEEP EP LR TOTAL FILE..      -> after so many rooms lived: the new kind (exam form), the mean over the kinds of childhood, how many of them stayed within .05"""
import sys, os; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y
E,J,DEV=Y.E,Y.J,Y.DEV; KIND,PER,KEEP,EP,LR,TOT,F=ARG[0],int(ARG[1]),int(ARG[2]),int(ARG[3]),float(ARG[4]),int(ARG[5]),ARG[6:]; OP=1901858568; OLD='yIL892ADGHKNPRJm'; REH=os.environ.get('OLD')=='1'; M=len(F); th=E.load(F); opt=E.Adam(th); opts=torch.full((M,),OP,dtype=torch.int32,device=DEV); g=torch.Generator(device=DEV).manual_seed(7); torch.manual_seed(7); f=lambda x:' '.join('%.2f'%v for v in x)
def exam():
    with torch.no_grad(): a=Y.lives(E.named(th),[(KIND,400)]+[(k,150) for k in OLD],OP,424242,True,floors=(.2,)); return a[KIND][0],torch.stack([a[k][0] for k in OLD])
def cat(a,b): return tuple(None if x is None else torch.cat([x,y],2)[:,:,-KEEP:].contiguous() for x,y in zip(a,b))
n0,o0=exam(); print(f'kind {KIND} | {PER} rooms a day, the last {KEEP} gone through {EP} times a night, lr {LR}, old rooms among them {REH} | at the start {f(n0)} | childhood {f(o0.mean(0))}',flush=True); buf=old=None; lived=0; marks=[TOT//8,TOT//4,TOT//2,TOT]
while lived<TOT:
    with torch.no_grad():
        Z=Y.lives(E.named(th),[(KIND,PER)],OP,99000000+lived,act=True,floors=(0.,.2) if PER>1 else (.2,),harm=1.,rec=True)[1]; buf=Z if buf is None else cat(buf,Z); lived+=PER
        if REH:
            c=max(1,PER); ks=[OLD[(lived//PER*7+j)%16] for j in range(min(c,16))]; q=[(k,c//len(ks)) for k in dict.fromkeys(ks)]; Zo=Y.lives(E.named(th),q,OP,98000000+lived,act=True,floors=(.2,),harm=1.,rec=True)[1]; old=Zo if old is None else cat(old,Zo); lived+=sum(c for _,c in q)
    if REH: E.learn_many(th,opt,[buf,old],g,opts=opts,gams=[.95,.95],lr=LR,epochs=EP,parts=min(4,buf[1].shape[2],old[1].shape[2]),cuts=[1,1])
    else: E.learn(th,opt,buf,g,opts=opts,gam=.95,lr=LR,epochs=EP,parts=min(4,buf[1].shape[2]))
    while marks and lived>=marks[0]:
        n,o=exam(); print(f'   {lived:5d} rooms ({lived*64/3600:.1f} h of its life) | new kind {f(n)} mean {float(n.mean()):.2f} | childhood {f(o.mean(0))}, kinds kept {[int((o[:,m]>=o0[:,m]-.05).sum()) for m in range(M)]} | broken {opt.bad.int().tolist()}',flush=True); marks.pop(0)
