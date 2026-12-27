"""how far does what it recalls get?  the same recall (its own channels, its own weights) carried by: the raw change the eye gave; the trace as it stores it; and what it finally foresees.  600 moments, never lived"""
import sys,pickle,torch,numpy as np,torch.nn.functional as F; from change import ChRecalling; D='D:/ATANOR-experiments/world-first/out/'; X=pickle.load(open(D+'bodies.pkl','rb'))[0]; torch.cuda.set_per_process_memory_fraction(.3)
for n in sys.argv[1:]:
    m=ChRecalling().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True),strict=False); m.eval(); R={}
    add=lambda k,g:R.setdefault(k,[]).append((g>0).float())
    with torch.no_grad():
        for b in range(0,600,50):
            o=X[b:b+50]; t=lambda f:torch.from_numpy(np.stack([f(x) for x in o])).cuda(); e,a,d=t(lambda x:x[0]).transpose(0,1),t(lambda x:x[1]).transpose(0,1),t(lambda x:x[2]).transpose(0,1).long()
            with torch.autocast('cuda',torch.bfloat16): v,w=[torch.cat(z).float() for z in zip(*[m.sense(e[k:k+10],a[k:k+10],e[k-1] if k else None) for k in range(0,240,10)])]; h,_=m.live(v,w,m.fresh(50,'cuda'),did=d); f=[m.sense(t(lambda x:x[i])[None],a[-1:],e[-1])[0][0].float() for i in (5,6)]
            h=h.float(); mem=m.lay(m.start(50,'cuda'),h,v,d); y=h[-1]; N=len(mem['k']); dv=torch.cat([torch.zeros(N-239,50,512,device='cuda'),v[1:]-v[:-1]]); on=mem['on'].clone(); on[:N-239]=False; P=[]; V=[]; Q=[]
            for j in (3,4):
                u=torch.tensor([x[j] for x in o],device='cuda'); q=m.qy(m.kn(y))+m.qa(m.act(u)); g=lambda x:x.view(len(x),50,m.heads,-1).permute(1,2,0,3); sc=(g(q[None])@g(mem['k']).transpose(-1,-2))[:,:,0]/(m.d/m.heads)**.5-(N-1-torch.arange(N,device='cuda')).float()*m.age.exp()[:,None]; p=sc.masked_fill(~on.T[:,None],-1e4).softmax(-1); P.append(torch.einsum('bhn,nbo->bho',p,dv)); V.append(torch.einsum('bhn,bhnz->bhz',p,g(mem['v'])).flatten(1)); Q.append(m.about(y,u,mem).float())
            out=[x-v[-1] for x in f]; val=[m.val(torch.cat([z,x],1)) for z,x in zip(out,f)]; dp=P[0]-P[1]; do=out[0]-out[1]
            add('raw change, all channels',(dp.mean(1)*do).sum(1)); [add(f'raw ch{i}',(dp[:,i]*do).sum(1)) for i in range(m.heads)]; add('trace as stored',((V[0]-V[1])*(val[0]-val[1])).sum(1)); add('in the aim of change',((m.came(P[0].mean(1))-m.came(P[1].mean(1)))*(m.came(out[0])-m.came(out[1]))).sum(1)); add('foreseen',((m.coming(Q[0])-m.coming(Q[1]))*(m.came(out[0])-m.came(out[1]))).sum(1))
    print(n,{k:round(float(torch.cat(x).mean()),3) for k,x in R.items()},flush=True)
