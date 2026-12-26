"""yesterdays with fast9/books.py: python tmp/booksday.py N SHEET KINDS DAYS FILE..  (env BOOKS)"""
import sys, copy, os; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, infant2 as I, books
J,DEV,A=Y.J,Y.DEV,I.A; C={}; books.use(J,C); n,sheet,kinds,days,F=int(ARG[0]),int(ARG[1]),ARG[2],int(ARG[3]),ARG[4:]; op=1901858568; BT=64; f=lambda x:' '.join('%.2f'%v for v in x.tolist())
def twin(w): z=copy.copy(w); z.__dict__={k:(v.clone() if torch.is_tensor(v) else v) for k,v in w.__dict__.items()}; return z
with torch.no_grad():
    p=J.load(F); M=len(F); N=M*n; V=lambda x:x.view(M,n,*x.shape[1:]).float(); g=torch.Generator(device=DEV).manual_seed(sheet); kn=[kinds[d%len(kinds)] for d in range(days)]+list(kinds); ws=[I.WORLDS[k](N,g,True) for k in kn]
    for w in ws:
        w.floor=.2; w.drain=.05
        if hasattr(w,'know') and w.know.dim()==2: w.know[:]=1.
    def go(w,st,felt,store,T):
        st=books.sleep(st)
        z=os.environ.get('NIGHT','').split(','); st=tuple(torch.zeros_like(x) if str(i) in z else x for i,x in enumerate(st)); out=[]; w.store,w.alive=store.clone(),torch.ones(N,dtype=torch.bool,device=DEV)
        for t in range(T):
            w.sense(); look,al=w.look,w.alive.float(); lg,_,_,st=J.beat(p,V(look),V(w.store),V(w.lamp),V(w.sound),V(felt),st,op); a=lg.reshape(N,A).argmax(1); rw,e,ok,pr,_=w.step(a); felt=J.felt_of(look,e,a,w.savour,al); out.append(V(ok&(al>0)).mean(1))
        return torch.stack(out),st,felt,w.store
    st=J.fresh(M,n,opts=op); felt=torch.zeros(N,17,device=DEV); store=ws[0].store; end=[]
    for d in range(days): o,st,felt,store=go(ws[d],st,felt,store,BT); end.append(o[-32:].mean(0))
    new,turn=C['new']/days,C['turn']/days; bk=[go(twin(ws[d]),st,felt,store,16)[0] for d in range(days-1)]; nw=[go(twin(ws[days+j]),st,felt,store,16)[0] for j in range(len(kinds))]; m=lambda L:torch.stack([x[:8].mean(0) for x in L]).mean(0); nv=m([nw[kinds.index(kn[d])] for d in range(days-1)])
    print(f'{"night" if books.NIGHT else "any time"} {"carry" if books.CARRY else "blank"} night clears [{os.environ.get("NIGHT","")}] books {books.G} | evening {f(torch.stack(end).mean(0))} | back {f(m(bk))} never {f(nv)} LEAD {f(m(bk)-nv)} | begun a day {f(new)} turned {f(turn)}',flush=True)
    print('   lead by kind',' '.join(f'{k} {float((m([bk[d] for d in range(days-1) if kn[d]==k])-m([nw[j]])).mean()):+.2f}' for j,k in enumerate(kinds) if k in kn[:days-1]),flush=True)
