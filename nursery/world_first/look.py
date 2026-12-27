"""what does it call up when about to move?  share of its recall that falls on traces of the same movement, against how many such traces there are"""
import sys,pickle,torch,numpy as np,torch.nn.functional as F; from change import ChRecalling; D='D:/ATANOR-experiments/world-first/out/'; X=pickle.load(open(D+'bodies.pkl','rb'))[0][:300]; torch.cuda.set_per_process_memory_fraction(.3)
for n in sys.argv[1:]:
    m=ChRecalling().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True),strict=False); m.eval(); S=[];C=[];AG=[];RD=[]
    with torch.no_grad():
        for b in range(0,300,50):
            o=X[b:b+50]; t=lambda f:torch.from_numpy(np.stack([f(x) for x in o])).cuda(); e,a,d=t(lambda x:x[0]).transpose(0,1),t(lambda x:x[1]).transpose(0,1),t(lambda x:x[2]).transpose(0,1).long()
            with torch.autocast('cuda',torch.bfloat16): v,w=[torch.cat(z) for z in zip(*[m.sense(e[k:k+10],a[k:k+10],e[k-1] if k else None) for k in range(0,240,10)])]; h,_=m.live(v,w,m.fresh(50,'cuda'),did=d)
            mem=m.lay(m.start(50,'cuda'),h.float(),v.float(),d); y=h[-1:].float(); 
            for j in (3,4):
                u=torch.tensor([x[j] for x in o],device='cuda')[None]; q=m.qy(m.kn(y))+m.qa(m.act(u)); f=lambda x:x.view(len(x),50,m.heads,-1).permute(1,2,0,3); N=len(mem['k']); sc=(f(q)@f(mem['k']).transpose(-1,-2))[:,:,0]/(m.d/m.heads)**.5; old=(N-1-torch.arange(N,device='cuda')).float(); sc=sc-old*m.age.exp()[:,None]; sc=sc.masked_fill(~mem['on'].T[:,None],-1e4); p=sc.softmax(-1); same=torch.cat([torch.zeros(N-240,50,dtype=torch.bool,device='cuda'),d==u]).T; S.append((p*same[:,None]).sum(2)); C.append(same.float().sum(1)/240); AG.append((p*old).sum(2))
                qs=m.qy(m.kn(y)); qa=m.qa(m.act(u)); RD.append(torch.stack([qs.std(-1).mean(),qa.std(-1).mean()]))
    S=torch.cat(S).mean(0); print(n,'recall on the same movement, by head:',[round(float(x),2) for x in S],'if it did not care %.2f'%torch.cat(C).mean(),'| how old, looks:',[int(x) for x in torch.cat(AG).mean(0)],'| pull of place %.2f of movement %.2f'%tuple(torch.stack(RD).mean(0).tolist()),flush=True)
