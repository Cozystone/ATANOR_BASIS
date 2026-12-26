"""does memory abstract?  A never seen room of a kind after 0, 1 or DAYS different rooms of that same kind in one life: share right in looks 1-8 and 9-24.  python tmp/gist.py N SHEET KINDS DAYS FILE..  (env BOOKS)"""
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
        z=os.environ.get('NIGHT','').split(','); st=tuple(torch.zeros_like(x) if str(i) in z else x for i,x in enumerate(st)); out=[]; w.store,w.alive=store.clone(),torch.ones(N,dtype=torch.bool,device=DEV)
        for t in range(T):
            w.sense(); look,al=w.look,w.alive.float(); lg,_,_,st=J.beat(p,V(look),V(w.store),V(w.lamp),V(w.sound),V(felt),st,op); a=lg.reshape(N,A).argmax(1); rw,e,ok,pr,_=w.step(a); felt=J.felt_of(look,e,a,w.savour,al); out.append(torch.stack([V(ok&(al>0)).mean(1),V(a==I.K).mean(1)]))
        return torch.stack(out),st,felt,w.store
    pass
    for j,k in enumerate(kinds):
        rows=[]
        for D in (0,1,days):
            g=torch.Generator(device=DEV).manual_seed(sheet+j); W=[I.WORLDS[k](N,g,True) for _ in range(days+1)]
            for w in W:
                w.store0=w.store.clone()
                w.floor=.2; w.drain=.05
                if hasattr(w,'know') and w.know.dim()==2: w.know[:]=1.
            st=J.fresh(M,n,opts=op); felt=torch.zeros(N,17,device=DEV); store=W[0].store
            for d in range(D): _,st,felt,store=go(W[d],st,felt,store,BT)
            o,*_=go(W[-1],st,felt,W[-1].store0,24); rows.append((o[:8,0].mean(0),o[8:,0].mean(0),o[:8,1].mean(0)))
        print(f'night clears [{os.environ.get("NIGHT","")}] books {books.G} room {k} | first 8: '+' | '.join(f'after {D}: {f(r[0])}' for D,r in zip((0,1,days),rows))+f' | rests {float(rows[0][2].mean()):.2f} {float(rows[2][2].mean()):.2f} | gain {float((rows[2][0]-rows[0][0]).mean()):+.3f} || 9-24 gain {float((rows[2][1]-rows[0][1]).mean()):+.3f}',flush=True)
