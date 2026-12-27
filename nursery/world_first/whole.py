"""Restless hand or whole strokes, in lives that really go on (12-28): the same child, the plain tables and a simple learner on the same exam.  python whole.py CHILD WANT_SEED..."""
import sys,pickle,torch,numpy as np,torch.nn.functional as F; from strokes import Strokes,wants; O='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.3); m=Strokes().cuda(); m.load_state_dict(torch.load(O+sys.argv[1]+'.pt',weights_only=True)); m.eval(); I=torch.arange(5,device='cuda')
def eye(x):
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16): x=x.cuda().float()/127.5-1; f=m.eye.net[:9](torch.cat([x,x*0],3).permute(0,3,1,2)); return torch.cat([F.adaptive_avg_pool2d(f,4).flatten(1),m.eye.net[9:](f)],1).float()
def strokes_of(D,lo,hi):      # stretches of one movement: (look before, last look, movement)
    r=[]; s=1
    while s<len(D):
        e=s
        while e+1<len(D) and D[e+1]==D[s] and e-s+1<hi: e+=1
        if e-s+1>=lo: r.append((s-1,e,D[s]))
        s=e+1
    return r
for seed in sys.argv[2:]:
    X=pickle.load(open(O+f'want_{seed}.pkl','rb')); R={}; by={}; print(f'seed {seed}: the child {sys.argv[1]}',{k:round(wants(m,X,k,16,2,how="plain"),3) for k in (240,960)},flush=True)
    for E,A,D,five,BE,BA,nm in X:
        E=torch.from_numpy(E); w=eye(torch.from_numpy(BE[:,-1]).contiguous()); now=eye(E[-1:])[0]; x=w-now
        for lo,hi in ((4,16),(8,16),(16,16)):
            S=strokes_of(D,lo,hi); S=[q for q in S if q[2] in five]; 
            if len(S)<5: R.setdefault(f'learner on strokes {lo}-{hi}',[]).append(torch.full((5,),.2)); R.setdefault(f'table on strokes {lo}-{hi}',[]).append(torch.full((5,),.2)); continue
            a=eye(E[[q[0] for q in S]]); b=eye(E[[q[1] for q in S]]); j=torch.tensor([list(five).index(q[2]) for q in S],device='cuda'); d=b-a; k=len(S); mu,sd=d.mean(0),d.std(0)+.05*d.std(); z=lambda q:(q-mu)/sd
            Mn=F.normalize(torch.stack([z(d)[j==q].sum(0)/((j==q).sum()+1) for q in range(5)]),dim=-1); t=((z(x)@Mn.T).argmax(1)==I).float().cpu()
            be,bs=b.mean(0),b.std(0)+.05*b.std(); aa,as_=a.mean(0),a.std(0)+.05*a.std(); U=torch.cat([z(d),(b-be)/bs,(a-aa)/as_],1); V=torch.cat([z(x),(w-be)/bs,((now-aa)/as_)[None].expand(5,-1)],1); c=2*U.shape[1]; s=torch.exp(-torch.cdist(V,U)**2/c)@torch.linalg.solve(torch.exp(-torch.cdist(U,U)**2/c)+.1*torch.eye(k,device='cuda'),torch.eye(5,device='cuda')[j]-.2)
            r=(s.argmax(1)==I).float().cpu(); R.setdefault(f'learner on strokes {lo}-{hi}',[]).append(r); R.setdefault(f'table on strokes {lo}-{hi}',[]).append(t); R.setdefault(f'number of strokes {lo}-{hi}',[]).append(torch.tensor([float(k)]))
        by.setdefault(nm,[]).append(float(r.mean()) if len(S)>=5 else .2)
    for q,v in sorted(R.items()): print(f'   {q:28s} {torch.cat(v).mean():.3f}')
    print('  ',{k:(round(float(np.mean(v)),2),len(v)) for k,v in sorted(by.items(),key=lambda z:-np.mean(z[1]))},flush=True)
