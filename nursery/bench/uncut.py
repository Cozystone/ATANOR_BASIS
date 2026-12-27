"""Does a mind that has lived on, room after room, still do what it does when born that minute?  The sixteen rooms of childhood visited one after another without anything being emptied, against a fresh start at each.   python bench/uncut.py LIVES_A_ROOM VISITS NAME=FILE[#COPY] .."""
import sys,os; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y
E,J,DEV=Y.E,Y.J,Y.DEV; n,V=int(ARG[0]),int(ARG[1]); sd=[]; nm=[]; beat,fresh=J.beat,J.fresh
for x in ARG[2:]:
    a,f=x.split('='); b=torch.load(f.split('#')[0],weights_only=True,map_location='cpu'); d=b['brain'][int(f.split('#')[1])] if 'brain' in b else b; sd.append(E.one(d)); nm.append(a)
th=torch.stack(sd).to(DEV); M=len(sd); C='yIL892ADGHKNPRJm'; NAMES=('born anew','lives on','lives on, core emptied at the door','lives on, memories emptied at the door'); g=torch.Generator(device=DEV).manual_seed(3); res={}; NAMES=NAMES[:int(os.environ.get('WAYS',4))]      # SHEET: which lives; WAYS=2: only born anew and lives on
for way in NAMES:
    last=[None]; rows=[]
    def b_(*a,**k): o=beat(*a,**k); last[0]=o[3]; return o
    def f_(m,k,dt=torch.float32,opts=0):
        z=fresh(m,k,dt,opts)
        if last[0] is None or way=='born anew': return z
        q=torch.randperm(k,generator=g,device=DEV); st=[x[:,q] for x in last[0]]
        for j in (0,) if 'core' in way else (1,4,5) if 'memories' in way else (): st[j]=z[j]
        return tuple(st)
    J.beat,J.fresh=b_,f_
    for v in range(V):
        with torch.no_grad(): r=Y.lives(E.named(th),[(k,n) for k in C],1901858568,int(os.environ.get('SHEET',717000))+v,True,floors=(.2,))
        rows.append(torch.stack([r[k][0] for k in C]))
    J.beat,J.fresh=beat,fresh; res[way]=rows; at=[x for x in (0,1,3,7,15,31,63) if x<V]
    for m in range(M): print(f'{nm[m]:7s} {way:40s}','right at visit',' '.join('%d: %.2f'%(x+1,rows[x][:,m].mean()) for x in at),'| rooms most hurt at the last',' '.join(f'{C[j]}{float(rows[-1][j,m]-res["born anew"][-1][j,m]):+.2f}' for j in (rows[-1][:,m]-res["born anew"][-1][:,m]).argsort()[:4].tolist()),flush=True)
