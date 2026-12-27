"""which kind of remembering carries the hand?  one expectation per movement, kept in different codes; the child's own eye, 600 moments never lived (a) and 300 in lived worlds (b)"""
import sys,pickle,torch,numpy as np,torch.nn.functional as F; from change import ChRecalling; D='D:/ATANOR-experiments/world-first/out/'; X,Y=pickle.load(open(D+'bodies.pkl','rb')); torch.cuda.set_per_process_memory_fraction(.3); n=sys.argv[1]
m=ChRecalling().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True),strict=False); m.eval()
for name,XX in (('never lived',X),('lived',Y)):
    R={}; add=lambda k,g:R.setdefault(k,[]).append((g>0).float())
    with torch.no_grad():
        for b in range(0,len(XX),50):
            o=XX[b:b+50]; B=len(o); t=lambda f:torch.from_numpy(np.stack([f(x) for x in o])).cuda(); e,a,d=t(lambda x:x[0]).transpose(0,1),t(lambda x:x[1]).transpose(0,1),t(lambda x:x[2]).transpose(0,1).long()
            with torch.autocast('cuda',torch.bfloat16): v,w=[torch.cat(z).float() for z in zip(*[m.sense(e[k:k+10],a[k:k+10],e[k-1] if k else None) for k in range(0,240,10)])]; h,_=m.live(v,w,m.fresh(B,'cuda'),did=d); f=[m.sense(t(lambda x:x[i])[None],a[-1:],e[-1])[0][0].float() for i in (5,6)]
            h=h.float(); mem=m.lay(m.start(B,'cuda'),h,v,d); nx=torch.cat([d[1:],d[-1:]]); q=m.coming(m.about(h,nx,mem))[:-1].float(); dv=v[1:]-v[:-1]; dd=d[1:]; ch=d[1:]!=d[:-1]; acts=torch.stack([torch.tensor([x[i] for x in o],device='cuda') for i in (3,4)]); out=torch.stack([x-v[-1] for x in f])
            i=torch.arange(B,device='cuda'); co=m.came(out); E=torch.stack([m.coming(m.about(h[-1],u,mem)) for u in acts]).float(); sur=m.came(dv)-q
            for r in ('mean',.03,.01):
                S=torch.zeros(B,19,sur.shape[-1],device='cuda'); K=torch.zeros(B,19,device='cuda')
                for k in range(239):
                    if r=='mean': K[i,dd[k]]+=1; S[i,dd[k]]+=(sur[k]-S[i,dd[k]])/(K[i,dd[k]]+3)[:,None]
                    else: S[i,dd[k]]+=r*(sur[k]-S[i,dd[k]])
                    if k+1 in (30,120,239):
                        for gn in ((1,2,4) if k==238 else (2,)): z=E+gn*S[i,acts]; add(f'own expectation + {gn} x surprise ({r}), after {k+1}',((z[0]-z[1])*(co[0]-co[1])).sum(1))
            add('own expectation alone',((E[0]-E[1])*(co[0]-co[1])).sum(1))
    print(name,{k:round(float(torch.cat(x).mean()),3) for k,x in R.items()},flush=True)
