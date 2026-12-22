"""C, stronger simple ways: is .64 really the most that plain association can do? Same lives as the exam (nobody starves)."""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I
torch.set_num_threads(3)
def run(hid,lr,keep,centre,err,bonus,n=4000):
    g=torch.Generator().manual_seed(3); w=I.WC(n,g,hid); I.Base.floor=.2; i=torch.arange(n); W=torch.zeros(n,8); hit=tot=0
    for t in range(I.L):
        w.sense(); X=w.look; X=X-X.mean(1,keepdim=True) if centre else X
        if t%4==0: tried=torch.zeros(n,3); 
        q=(X*W[:,None]).sum(2); q=torch.where(tried!=0,tried*bonus,q) if bonus else q       # what this very thing brought this time beats the guess
        a=q.add(torch.rand(n,3)*1e-3).argmax(1); p=w.probe.clone(); ok=a==w.best; hit+=int((ok&p).sum()); tot+=int(p.sum()); v=w.v[i,a]/I.GAIN; w.step(a)
        x=X[i,a]; W=keep*W+lr*((v-(W*x).sum(1)) if err else v)[:,None]*x/((x*x).sum(1,keepdim=True)+1e-6 if err else 1.); tried[i,a]=torch.where(v==0,.01,v)
    I.Base.floor=0.; return hit/tot
def ridge(hid,lam,centre,n=4000,bonus=9.):
    """remembers every touch exactly and fits the best straight line anew each time - far beyond one synapse sheet"""
    g=torch.Generator().manual_seed(3); w=I.WC(n,g,hid); I.Base.floor=.2; i=torch.arange(n); M=lam*torch.eye(8).repeat(n,1,1); b=torch.zeros(n,8); hit=tot=0
    for t in range(I.L):
        w.sense(); X=w.look; X=X-X.mean(1,keepdim=True) if centre else X
        if t%4==0: tried=torch.zeros(n,3); W=torch.linalg.solve(M,b)
        q=torch.where(tried!=0,tried*bonus,(X*W[:,None]).sum(2)); a=q.add(torch.rand(n,3)*1e-3).argmax(1); p=w.probe.clone(); ok=a==w.best; hit+=int((ok&p).sum()); tot+=int(p.sum()); v=w.v[i,a]/I.GAIN; w.step(a); new=tried[i,a]==0; x=X[i,a]*new[:,None]; M=M+x[:,:,None]*x[:,None]; b=b+v[:,None]*x; tried[i,a]=torch.where(v==0,.01,v)
    I.Base.floor=0.; return hit/tot
if sys.argv[1]=='s':
    R=[(run(True,lr,keep,c,e,b,1200),lr,keep,c,e,b) for lr in (.05,.1,.2,.4,.8) for keep in (1.,.98) for c in (0,1) for e in (0,1) for b in (0,9.)]; R.sort(reverse=True)
    for r in R[:4]: print('one sheet',round(run(True,*r[1:]),3),'rate',r[1],'keep',r[2],'centred',r[3],'by error',r[4],'this-time first',bool(r[5]),flush=True)
else:
    for c in (0,1):
        for lam in (.1,.5,2.): print('best line over all touches, centred',c,'lam',lam,round(ridge(True,lam,c),3),flush=True)
