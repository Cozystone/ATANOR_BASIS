"""Which part of the old hand's advantage could a living child have?  (12-28)  The old hand saw all five movements from the very same moment, which no life gives.  Here each moment gives only ONE movement, held whole (16 looks): 60 moments = 960 looks, just the child's own time.  python ceil2.py SEED"""
import sys,pickle,torch,numpy as np,torch.nn.functional as F; from strokes import Strokes; O='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.2); m=Strokes().cuda(); m.load_state_dict(torch.load(O+'s5.pt',weights_only=True)); m.eval(); X=pickle.load(open(O+f'ceil_{sys.argv[1]}.pkl','rb')); R={}; I=torch.arange(5,device='cuda'); g=torch.Generator(device='cuda').manual_seed(1)
def eye(x):
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16): x=torch.from_numpy(x).cuda().float()/127.5-1; f=m.eye.net[:9](torch.cat([x,x*0],3).permute(0,3,1,2)); return torch.cat([F.adaptive_avg_pool2d(f,4).flatten(1),m.eye.net[9:](f)],1).float()
full=max(len(x[0]) for x in X)
for N,L,T,nm,_ in X:
    if len(N)<full or not T[-6:].any(): continue
    K=len(N)-6; te=torch.from_numpy(T[-6:]).cuda(); a=eye(N); b=eye(L.reshape(-1,64,64,3)).view(len(N),5,-1); d=b-a[:,None]
    for k in (15,30,K):
        for rep in range(4):
            j=torch.cat([torch.randperm(5,device='cuda',generator=g) for _ in range(k//5+1)])[:k]; i=torch.arange(K-k,K,device='cuda'); tr=d[i,j]; mu=tr.mean(0); sd=tr.std(0)+.05*tr.std(); z=lambda q:(q-mu)/sd
            Mn=torch.stack([z(tr)[j==q].sum(0)/((j==q).sum()+1) for q in range(5)]); r=lambda s:(s.argmax(1)==I)[te].float().mean(1); R.setdefault(f'table, {k} whole strokes',[]).append(r(torch.einsum('nwd,jd->nwj',z(d[K:]),F.normalize(Mn,dim=-1))))
            be,bs=b[i,j].mean(0),b[i,j].std(0)+.05*b.std(); aa,as_=a[i].mean(0),a[i].std(0)+.05*a.std(); U=torch.cat([z(tr),(b[i,j]-be)/bs,(a[i]-aa)/as_],1); V=torch.cat([z(d[K:]),(b[K:]-be)/bs,((a[K:]-aa)/as_)[:,None].expand(-1,5,-1)],2).flatten(0,1); c=2*U.shape[1]; s=(torch.exp(-torch.cdist(V,U)**2/c)@torch.linalg.solve(torch.exp(-torch.cdist(U,U)**2/c)+.1*torch.eye(k,device='cuda'),torch.eye(5,device='cuda')[j]-.2)).view(6,5,5); R.setdefault(f'learner, {k} whole strokes',[]).append(r(s))
for q,v in R.items(): v=torch.cat(v); print(f'{q:28s} {v.mean():.3f}')
