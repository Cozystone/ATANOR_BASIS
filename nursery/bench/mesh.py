"""Do the parts of the child turn one another?  In asked looks: right by its choosing; right by its own foresight; and when foresight knew and the choice did not (and the reverse)"""
import sys; sys.path[:0]=['fast9','.']; F=sys.argv[1]; R=sys.argv[2]; sys.argv=['x','-']
import torch, anyroom as Y
E,J,I,D,A=Y.E,Y.J,Y.I,Y.DEV,Y.A; OP=1901858568; print('gifts set:',[1<<b for b in range(31) if OP>>b&1],'| recall heard by the core (16, 32):',bool(OP&48)); p=E.named(E.load([F])); n=1500
for room in R:
    with torch.no_grad():
        g=torch.Generator(device=D).manual_seed(606060); w=I.WORLDS[room](n,g,True); w.floor=.2; w.harm=1.; w.room=room; w.wide=n; V=lambda x:x.view(1,n,*x.shape[1:]).float(); st=J.fresh(1,n,opts=OP); felt=torch.zeros(n,17,device=D); c=torch.zeros(2,2,device=D)
        for t in range(J.L):
            w.sense(); al=w.alive.float(); snd=w.sound if torch.is_tensor(w.sound) else torch.zeros(n,8,device=D); lamp=w.lamp if torch.is_tensor(w.lamp) else torch.zeros(n,device=D); look=w.look.clone(); lg,_,fo,st=J.beat(p,V(look),V(w.store),V(lamp),V(snd),V(felt),st,OP); a=lg.reshape(n,A).argmax(1); b=fo.reshape(n,A).argmax(1); best=w.best.clone(); r,e,ok,pr,_=w.step(a); led=getattr(w,'wire',None); eb=b if led is None else led[torch.arange(n,device=D),b]; k=eb==best
            for i in (0,1):
                for j in (0,1): c[i,j]+=((ok==bool(i))&(k==bool(j))&pr).sum()
            felt=J.felt_of(look,e,a,w.savour if hasattr(w,'savour') else r,al)
    c=c/c.sum(); print(room,'choice right %.2f | foresight right %.2f | either right %.2f | foresight knew, choice did not %.2f | choice knew, foresight did not %.2f'%(c[1].sum(),c[:,1].sum(),1-c[0,0],c[0,1],c[1,0]),flush=True)
