"""A world without food: three things in shuffled places, the belly always full, no touch does anything to the body.  Does it still act, and does it go to what is new?  At look 120 one of the three is replaced by a thing never seen.
with food: the same, one of the three feeds (belly pinned full all the same).   python tmp/nofood.py N DICE FILE.."""
import sys; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, infant2 as I
J,DEV,K,A,D=Y.J,I.DEV,I.K,I.A,I.D; n,dice,F=int(ARG[0]),int(ARG[1]),ARG[2:]; op=1901858568; p=J.load(F); M=len(F); N=M*n; V=lambda x:x.view(M,n,*x.shape[1:]).float(); f=lambda x:' '.join('%.2f'%v for v in x.tolist())
with torch.no_grad():
    for nm,food in (('no food at all',0.),('one of them feeds',1.)):
        g=torch.Generator(device=DEV).manual_seed(dice); r=lambda *s:torch.rand(*s,generator=g,device=DEV); w=I.WORLDS['A'](N,g,True); th=w.looks(4) if hasattr(w,'looks') else None; i=torch.arange(N,device=DEV); st=J.fresh(M,n,opts=op); felt=torch.zeros(N,17,device=DEV); al=torch.ones(N,device=DEV); full=torch.ones(N,device=DEV); rest=torch.zeros(6,M,device=DEV); pick=torch.zeros(6,M,4,device=DEV); same=torch.zeros(6,M,device=DEV); prev=torch.full((N,),-1,device=DEV)
        for t in range(240):
            ids=r(N,3).argsort(1); ids=torch.where((ids==2)&(t>=120),3,ids); look=th[i[:,None],ids]; lg,_,_,st=J.beat(p,V(look),V(full),V(torch.zeros(N,device=DEV)),V(torch.zeros(N,I.W,device=DEV)),V(felt),st,op); a=lg.reshape(N,A).argmax(1); e=a; k=torch.where(a<K,ids[i,a.clamp(max=2)],-1); sv=torch.where(a<K,torch.where(k==0,.25,-.12)*food,0.)
            q=t//40; rest[q]+=V(a==K).mean(1)/40; same[q]+=V((k==prev)&(k>=0)).mean(1)/40; [pick[q,:,j].add_(V(k==j).mean(1)/40) for j in range(4)]; prev=k; felt=J.felt_of(look,e,a,sv,al)
        print(nm); print('   rests, by sixths of the life (mean of births):',f(rest.mean(1)),'| 4286:',f(rest[:,-1])); print('   goes to the same thing as a look ago:',f(same.mean(1))); print('   after the new thing came (looks 120-160), 4 births: goes to the new',f(pick[3,:,3]),'| to each of the old two',f((pick[3,:,0]+pick[3,:,1])/2),'| before, to the one it replaced',f(pick[2,:,2]))
