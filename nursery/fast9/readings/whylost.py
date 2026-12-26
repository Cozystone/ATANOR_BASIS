"""Why does yesterday not come back?  One life, DAYS days of 64 looks in different rooms, then back to each room, from the same moment, with different parts of the brain's state put back to how they were when that day ended.
now: as it is | sheets: what is written put back | +trust: and which sheet is believed | +core: everything as that evening | new: a room of that kind never seen, as it is.    right share in looks 1-8 (first 4 | 5-8)
python tmp/whylost.py N SHEET KINDS DAYS FILE.."""
import sys, copy; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, infant2 as I
J,DEV,K,A=Y.J,Y.DEV,I.K,I.A; n,sheet,kinds,days,F=int(ARG[0]),int(ARG[1]),ARG[2],int(ARG[3]),ARG[4:]; op=1901858568; BT=64; f=lambda x:' '.join('%.2f'%v for v in x.tolist())
def twin(w): z=copy.copy(w); z.__dict__={k:(v.clone() if torch.is_tensor(v) else v) for k,v in w.__dict__.items()}; return z
@torch.no_grad()
def main():
    p=J.load(F); M=len(F); N=M*n; g=torch.Generator(device=DEV).manual_seed(sheet); kn=[kinds[d%len(kinds)] for d in range(days)]+list(kinds); ws=[I.WORLDS[k](N,g,True) for k in kn]
    for w in ws:
        w.floor=.2; w.drain=.05
        if hasattr(w,'know') and w.know.dim()==2: w.know[:]=1.
    V=lambda x:x.view(M,n,*x.shape[1:]).float()
    def go(w,st,felt,store,T):
        out=[]; w.store,w.alive=store.clone(),torch.ones(N,dtype=torch.bool,device=DEV)
        for t in range(T):
            w.sense(); look,al=w.look,w.alive.float(); lg,_,_,st=J.beat(p,V(look),V(w.store),V(w.lamp),V(w.sound),V(felt),st,op); a=lg.reshape(N,A).argmax(1); rw,e,ok,pr,_=w.step(a); felt=J.felt_of(look,e,a,w.savour,al); out.append(V(ok&(al>0)).mean(1))
        return torch.stack(out),st,felt,w.store
    st=J.fresh(M,n,opts=op); felt=torch.zeros(N,17,device=DEV); store=ws[0].store; eve,end=[],[]
    for d in range(days): o,st,felt,store=go(ws[d],st,felt,store,BT); eve.append(st); end.append(o[-32:].mean(0))
    res={}
    for d in range(days):
        for nm,back in (('now',()),('sheets',(1,4)),('+trust',(1,4,5)),('+core',tuple(range(len(st))))):
            s=tuple(eve[d][j] if j in back else x for j,x in enumerate(st)); res.setdefault((kn[d],nm),[]).append(go(twin(ws[d]),s,felt,store,8)[0])
    for j,k in enumerate(kinds): res[(k,'new')]=[go(twin(ws[days+j]),st,felt,store,8)[0]]
    for k in kinds: print(k,'evening',f(torch.stack([end[d] for d in range(days) if kn[d]==k]).mean(0)),'|',' | '.join(nm+' '+f(torch.stack(res[(k,nm)]).mean((0,1))) for nm in ('new','now','sheets','+trust','+core')),flush=True)
    # how much of what was written that evening is still there tonight
    for d in range(days): c=lambda j:(torch.nn.functional.cosine_similarity(eve[d][j].flatten(2),st[j].flatten(2),2).mean(1)); print('   day',d,kn[d],'likeness tonight: sheets',f(c(1)),'bank',f(c(4)))
main()
