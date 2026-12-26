"""room Q read fairly: once hunger has begun, how many looks until the first bite, and is it the right one"""
import sys; F=sys.argv[2:]; R=sys.argv[1]; sys.argv=['x']; sys.path[:0]=['tmp','fast9','.']; import foresee as Q, torch
E,J,I,DEV,A,OP=Q.E,Q.J,Q.I,Q.DEV,Q.A,Q.OP; p=E.named(E.load(F)); M=len(F)
for r_ in R:
    n=2000; N=M*n; g=torch.Generator(device=DEV).manual_seed(424243); w=I.WORLDS[r_](N,g,True); w.floor=.2; w.harm=1.; V=lambda x:x.view(M,n,*x.shape[1:]).float(); st=J.fresh(M,n,opts=OP); felt=torch.zeros(N,17,device=DEV); first=torch.full((N,),-1.,device=DEV); wait=torch.zeros(N,device=DEV); looked=torch.zeros(N,device=DEV); kn=torch.zeros(N,device=DEV)
    with torch.no_grad():
        for t in range(64):
            w.sense(); al=w.alive.float(); look=w.look.clone(); lg,_,fo,st=J.beat(p,V(look),V(w.store),V(w.lamp),V(w.sound if torch.is_tensor(w.sound) else torch.zeros(N,8,device=DEV)),V(felt),st,OP); a=lg.reshape(N,A).argmax(1); h=w.hungry.clone(); best=w.best.clone(); on=h&(first<0); kn=torch.where(w.probe,w.know.float(),kn); looked+=((a<3)&~h).float(); r,e,ok,pr,_=w.step(a); bite=on&(e<3); first=torch.where(bite,(e==best).float(),first); wait+=(on&~bite).float(); felt=J.felt_of(look,e,a,w.savour,al)
    b=first>=0; sh=lambda x,m:' '.join('%.2f'%float((x*m).view(M,n).sum(1)[i]/m.view(M,n).sum(1)[i].clamp(min=1)) for i in range(M)); one=torch.ones(N,device=DEV)
    print(r_,'ever bites',sh(b.float(),one),'| first bite right',sh(first.clamp(min=0),b.float()),'| looks waited',sh(wait,one),'| touches while calm',sh(looked,one),'| had found out before hunger',sh(kn,one))
