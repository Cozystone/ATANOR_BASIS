"""Price of ample memory, no rearing: the same grown brain with G notebooks instead of one (a notebook = all its sheets).  At every look each notebook, and one still blank, has foreseen what the last act would bring; how far off each was is remembered (fading by FADE a look).
The one least off is open: it alone is read, written and ages.  If the blank one is least off, it is begun, in the place of the one longest unused.  Nobody says that the room has changed.
python tmp/ample.py N SHEET KINDS DAYS G:FADE:BLANK,.. FILE..      G=1: as now"""
import sys, copy; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, infant2 as I
J,DEV,K,A=Y.J,Y.DEV,I.K,I.A; n,sheet,kinds,days,arms,F=int(ARG[0]),int(ARG[1]),ARG[2],int(ARG[3]),ARG[4].split(','),ARG[5:]; op=1901858568; BT=64; f=lambda x:' '.join('%.2f'%v for v in x.tolist()); OWN=(1,4,5)
def twin(w): z=copy.copy(w); z.__dict__={k:(v.clone() if torch.is_tensor(v) else v) for k,v in w.__dict__.items()}; return z
class Mind:
    def __init__(s,p,M,G,fade,blank): s.p,s.M,s.G,s.fade,s.b=p,M,G,fade,blank; C=G+(G>1); s.C=C; s.st=J.fresh(M,n*C,opts=op); s.E=torch.zeros(M,n,C,device=DEV); s.age=torch.zeros(M,n,C,device=DEV); s.on=torch.zeros(M,n,dtype=torch.long,device=DEV); s.used=torch.zeros(M,n,C,dtype=torch.bool,device=DEV); s.used[:,:,0]=True; s.swaps=torch.zeros(M,device=DEV); s.opened=torch.zeros(M,device=DEV); s.B=torch.full((M,n,C,16,8),99.,device=DEV); s.at=torch.zeros(M,n,C,dtype=torch.long,device=DEV); s.t=0
    def copy(s): z=copy.copy(s); z.__dict__={k:(v.clone() if torch.is_tensor(v) and k!='p' else v) for k,v in s.__dict__.items()}; z.st=tuple(x.clone() for x in s.st); return z
    def look(s,*x):
        M,C=s.M,s.C; r=lambda v:v.repeat_interleave(C,1); L0=s.st[5]; lg,_,_,new=J.beat(s.p,*[r(v) for v in x],s.st,op); lg=lg.view(M,n,C,-1)
        if C==1: s.st=new; return lg[:,:,0]
        inc=(new[5]-J.LAMB*L0); w=(-s.p['bank.trust'][:,None,:1].exp()*L0+s.p['bank.trust'][:,None,1:]).softmax(2); off=(inc*w).sum(2).view(M,n,C); off=torch.cat([off[:,:,:-1],off[:,:,-1:]*s.b],2)      # the last place is the blank one
        if s.fade<0: off=s.scene(x[0])
        s.E=max(s.fade,0.)*s.E+off; ok=s.used.clone(); ok[:,:,-1]=True; now=s.E.masked_fill(~ok,1e9); best=now.argmin(2); keep=now.gather(2,s.on[...,None])[...,0]<=now.gather(2,best[...,None])[...,0]+1e-9; on=torch.where(keep,s.on,best); s.swaps+=(on!=s.on).float().mean(1)
        fresh=on==C-1; s.opened+=fresh.float().mean(1); s.age=s.age+1; slot=torch.where(s.used[:,:,:-1],s.age[:,:,:-1],1e9).argmax(2); pick=on[...,None,None]
        one=torch.nn.functional.one_hot(on,C).bool(); place=torch.where(fresh,slot,on); out=lg.gather(2,on[...,None,None].expand(-1,-1,1,lg.shape[3]))[:,:,0]; st=[]
        for j,(a,b) in enumerate(zip(s.st,new)):
            if j not in OWN: st.append(b); continue
            a,b=a.view(M,n,C,*a.shape[2:]),b.view(M,n,C,*b.shape[2:]); e=lambda q:q.view(M,n,C,*[1]*(a.dim()-3)); src=b.gather(2,on.view(M,n,1,*[1]*(a.dim()-3)).expand(-1,-1,1,*a.shape[3:])); z=torch.where(e(torch.nn.functional.one_hot(place,C).bool()),src,a); z[:,:,-1]=0.; st.append(z.flatten(1,2))
        e_=s.E.gather(2,on[...,None]); hot=torch.nn.functional.one_hot(place,C).bool(); s.E=torch.where(hot,e_,s.E); s.E[:,:,-1]=torch.where(fresh,e_[...,0]*1.,s.E[:,:,-1]); s.used=s.used|hot; s.used[:,:,-1]=False; s.age=torch.where(hot,0.,s.age); s.on=place; s.st=tuple(st)
        if s.fade<0: s.note(x[0],hot,fresh)
        return out
    def known(s,v): return (v[:,:,None,:,None]-s.B[:,:,:,None]).norm(dim=5).amin(4)<-s.fade      # M n C K: is this thing known to that notebook
    def scene(s,v): k=s.known(v).float().sum(3); z=-k; z[:,:,-1]=-.5; return z      # the blank one is taken when no notebook knows a single thing in view
    def note(s,v,hot,fresh):
        i=torch.arange(s.M,device=DEV)[:,None].expand(-1,n); j=torch.arange(n,device=DEV)[None].expand(s.M,-1); c=s.on
        s.B[i[fresh],j[fresh],c[fresh]]=99.; s.at[i[fresh],j[fresh],c[fresh]]=0
        for k in range(K): new=~s.known(v)[i,j,c][:,:,k]; I_,J_,C_=i[new],j[new],c[new]; s.B[I_,J_,C_,s.at[I_,J_,C_]%16]=v[I_,J_,k].float(); s.at[I_,J_,C_]+=1
@torch.no_grad()
def main():
    p=J.load(F); M=len(F); N=M*n; V=lambda x:x.view(M,n,*x.shape[1:]).float()
    for arm in arms:
        G,fade,bl=arm.split(':'); g=torch.Generator(device=DEV).manual_seed(sheet); kn=[kinds[d%len(kinds)] for d in range(days)]+list(kinds); ws=[I.WORLDS[k](N,g,True) for k in kn]
        for w in ws:
            w.floor=.2; w.drain=.05
            if hasattr(w,'know') and w.know.dim()==2: w.know[:]=1.
        def go(w,m,felt,store,T):
            out=[]; w.store,w.alive=store.clone(),torch.ones(N,dtype=torch.bool,device=DEV)
            for t in range(T):
                w.sense(); look,al=w.look,w.alive.float(); a=m.look(V(look),V(w.store),V(w.lamp),V(w.sound),V(felt)).reshape(N,A).argmax(1); rw,e,ok,pr,_=w.step(a); felt=J.felt_of(look,e,a,w.savour,al); out.append(V(ok&(al>0)).mean(1))
            return torch.stack(out),felt,w.store
        m=Mind(p,M,int(G),float(fade),float(bl)); felt=torch.zeros(N,17,device=DEV); store=ws[0].store; end=[]
        for d in range(days): o,felt,store=go(ws[d],m,felt,store,BT); end.append(o[-32:].mean(0))
        op_=m.opened/days; sw_=m.swaps/days; bk=[go(twin(ws[d]),m.copy(),felt,store,16)[0] for d in range(days)]; nw=[go(twin(ws[days+j]),m.copy(),felt,store,16)[0] for j in range(len(kinds))]; m8=lambda L,a,b:torch.stack([x[a:b].mean(0) for x in L]).mean(0); d_=days-1      # the last day is still in hand and is not counted as coming back
        print(f'notebooks {G} fade {fade} blank x{bl} | evening {f(torch.stack(end).mean(0))} | back 1-8 {f(m8(bk[:d_],0,8))} never {f(m8(nw,0,8))} LEAD {f(m8(bk[:d_],0,8)-m8([nw[kinds.index(kn[d])] for d in range(d_)],0,8))} | 9-16 back {f(m8(bk[:d_],8,16))} never {f(m8(nw,8,16))} | begun a day {f(op_)} turned {f(sw_)}',flush=True)
        print('        lead by kind',' '.join(f'{k} {float((m8([bk[d] for d in range(d_) if kn[d]==k],0,8)-m8([nw[j]],0,8)).mean()):+.2f}' for j,k in enumerate(kinds) if k in kn[:d_]),flush=True)
main()
