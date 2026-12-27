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
            def mean(z,use): W=torch.stack([((dd==u)&use).float() for u in acts]); return torch.einsum('jtb,tbz->jbz',W,z)/W.sum(1).clamp(min=1)[...,None]
            al=torch.ones_like(ch); go=lambda k,z,oo,use=al:add(k,(lambda M:((M[0]-M[1])*(oo[0]-oo[1])).sum(1))(mean(z,use)))
            go('change, eye',dv,out); go('change, eye, latest 120',dv*(torch.arange(239,device='cuda')>=119)[:,None,None],out); ls=lambda z:z/(z.norm(dim=-1,keepdim=True)+2); go('change, eye, evened',ls(dv),ls(out)); go('change, aim',m.came(dv),m.came(out)); go('surprise, aim',m.came(dv)-q,m.came(out)); pd=torch.cat([torch.zeros_like(dv[:1]),dv[:-1]]); go('change less the last change',dv-pd,out); go('at a fresh movement only',dv,out,ch)
            # a leaky, error-corrected expectation: one common part and one per movement
            for r in (.03,.1):
                C=torch.zeros(B,512,device='cuda'); M=torch.zeros(B,19,512,device='cuda'); i=torch.arange(B,device='cuda')
                for k in range(239): er=dv[k]-C-M[i,dd[k]]; C=C+r*er; M[i,dd[k]]=M[i,dd[k]]+r*er
                add(f'corrected by error, rate {r}',((M[i,acts[0]]-M[i,acts[1]])*(out[0]-out[1])).sum(1))
            # least squares on [movement, last change (32 main directions)]
            U=torch.pca_lowrank(pd.transpose(0,1),32,center=False)[2]; Z=torch.cat([F.one_hot(dd,19).float().transpose(0,1),torch.einsum('tbz,bzk->btk',pd,U)/8],2); G=Z.transpose(1,2)@Z+3*torch.eye(51,device='cuda'); Wt=torch.linalg.solve(G,Z.transpose(1,2)@dv.transpose(0,1)); add('movement apart from momentum',((Wt[i,acts[0]]-Wt[i,acts[1]])*(out[0]-out[1])).sum(1))
    print(name,{k:round(float(torch.cat(x).mean()),3) for k,x in R.items()},flush=True)
