"""Does the strength of correction matter? Room G's exam, a hand with one line w on looks through a random 24-wide layer (what a synapse sheet can hold), no body limits.
add: w += step*y*d (the hebb way). fix S: w += S*(y - w.d) d/|d|^2 with S the share of the error put right at once. d = touched look minus the other's, or the touched look only ('one').   python stepsize.py WAY STEP WHAT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I
torch.set_num_threads(3); K=I.K; n=3000; i=torch.arange(n); way,step,what=sys.argv[1],float(sys.argv[2]),sys.argv[3]
g=torch.Generator().manual_seed(4); I.Base.floor=.2; W=I.WORLDS['G'](n,g,True); I.Base.floor=0.; R=torch.randn(n,I.D,24,generator=g); w=torch.zeros(n,24); hit=tot=nh=nt=dh=dt=0; S=torch.zeros(n,W.m); C=torch.zeros(n,W.m)
for t in range(64):
    W.sense(); L=W.look; blank=L.abs().sum(2)<1e-6; f=torch.tanh(torch.bmm(L,R)/I.D**.5); ids=(L[:,:,None]-W.base[:,None]).abs().sum(3).argmin(2); avg=(S/C.clamp(min=1)).gather(1,ids)
    sc=torch.where(blank,-99.,(f*w[:,None]).sum(2)+torch.randn(n,K,generator=g)*.05); a=sc.argmax(1); oth=torch.where(blank|torch.nn.functional.one_hot(a,K).bool(),-1.,1.).argmax(1); ok=a==W.best; pr=W.probe; af=avg.masked_fill(blank,-99.).argmax(1)!=W.best
    hit+=int(ok[pr].sum()); tot+=int(pr.sum()); dh+=int(ok[pr&af].sum()); dt+=int((pr&af).sum())
    if 30<=t<44: nh+=int(ok.sum()); nt+=n
    y=torch.where(W.v[i,a]>0,1.,-1.); S[i,ids[i,a]]+=y; C[i,ids[i,a]]+=1; d=f[i,a]-(f[i,oth] if what=='pair' else 0); s=(w*d).sum(1); w=w+(step*(y-s)/d.square().sum(1).clamp(min=1e-3) if way=='fix' else step*y)[:,None]*d; W.step(a)
print(f'{way} {step} {what}: neighbours late {nh/nt:.2f} | far {hit/tot:.2f} | where the average feeling is wrong {dh/max(1,dt):.2f}')
