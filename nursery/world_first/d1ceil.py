"""How much is there to learn in this world beyond a plain sum? The same question put to a strong brainless learner that may go over eight hours of lives again and again, against the plain sum given the same eight hours. python d1ceil.py"""
import numpy as np,torch,time
D='cuda'; N,M=27273,2700; H=8; t0=time.time(); Z=torch.from_numpy(np.load('out/d1lives.npy')).to(D); mu,sd=Z[:,:N].mean((0,1)),Z[:,:N].std((0,1))+1e-3; Z=((Z-mu)/sd).clamp(-5,5); S,U=Z[...,:54],Z[...,54:]
P=torch.cat([torch.roll(Z,j,1) for j in range(8)]+[torch.roll(U,-j,1) for j in range(1,H+1)],-1); Y=torch.roll(S,-H,1)-S
q=torch.arange(200,N-H,device=D); X=P[:,q].reshape(-1,P.shape[-1]); T=Y[:,q].reshape(-1,54); lo=N+30
def marks(f,nm):
    for k,kn in enumerate(('same','quicker','sweep','held')):
        i=torch.arange(N+k*M+30,N+(k+1)*M-H,device=D); r=[]
        for l in range(4,8): y=Y[l,i]; e=((f(P[l,i])-y)**2).mean(0); b=(y**2).mean(0); r.append([1-(e[a:c].sum()/b[a:c].sum()).item() for a,c in((0,16),(16,32),(32,54))])
        r=np.array(r); print(f'{nm:22s} {kn:8s} joints %.3f speed %.3f skin %.3f  all %.3f +- %.3f'%(*r.mean(0),r.mean(),r.mean(1).std()/2),flush=True)
o=lambda x:torch.cat([x,torch.ones_like(x[:,:1])],1); A=o(X).double(); G=A.T@A; G.diagonal().add_(300.); w=torch.linalg.solve(G,A.T@T.double()).float(); marks(lambda x:o(x)@w,'plain sum, 8 h')
torch.manual_seed(0); net=torch.nn.Sequential(torch.nn.Linear(X.shape[1],1024),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(1024,1024),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(1024,54)).to(D); R=T-o(X)@w; opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.05); E=12000; sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,E)
for i in range(E): j=torch.randint(len(X),(1024,),device=D); loss=((net(X[j])-R[j])**2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
net.eval()
with torch.no_grad(): marks(lambda x:o(x)@w+net(x),'sum + net, over & over')
print('%.0f s'%(time.time()-t0))
