"""What kind of remembering would inference need? Hands on room G's exam, choosing for themselves, no body limits. Each keeps one number per thing.
average: how the thing has felt, on average. correcting: the number moves only by what it did not already say (pair difference foretold against what was felt), the touched thing up and the other down.
one-sided: the same error, but only the touched thing moves. also-rival: touched thing averaged up, the other averaged down, no error.   prints right on inner far pairs, and where the average feeling disagrees with the order"""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I, sys
torch.set_num_threads(4); K=I.K; n=4000; i=torch.arange(n)
for way in sys.argv[1:]:
    g=torch.Generator().manual_seed(4); I.Base.floor=.2; W=I.WORLDS['G'](n,g,True); I.Base.floor=0.; m=W.m; X=torch.zeros(n,m); S=torch.zeros(n,m); C=torch.zeros(n,m); hit=tot=dh=dt=nh=nt=0
    for t in range(64):
        W.sense(); L=W.look; ids=(L[:,:,None]-W.base[:,None]).abs().sum(3).argmin(2); blank=L.abs().sum(2)<1e-6; avg=(S/C.clamp(min=1)).gather(1,ids); sc=torch.where(blank,-99.,(avg if way=='average' else X.gather(1,ids))+torch.randn(n,K,generator=g)*.05); a=sc.argmax(1)
        oth=torch.where(blank|torch.nn.functional.one_hot(a,K).bool(),-1.,1.).argmax(1); ia,ib=ids[i,a],ids[i,oth]; ok=a==W.best; pr=W.probe
        af=avg.masked_fill(blank,-99.).argmax(1)!=W.best
        hit+=int(ok[pr].sum()); tot+=int(pr.sum()); dh+=int(ok[pr&af].sum()); dt+=int((pr&af).sum())
        if 30<=t<44: nh+=int(ok.sum()); nt+=n
        y=torch.where(W.v[i,a]>0,1.,-1.); S[i,ia]+=y; C[i,ia]+=1; d=X[i,ia]-X[i,ib]
        if way=='correcting': e=.5*(y-d.tanh()); X[i,ia]+=e; X[i,ib]-=e
        if way=='one-sided': X[i,ia]+=.7*(y-d.tanh())
        if way=='also-rival': X[i,ia]+=.3*y; X[i,ib]-=.3*y
        W.step(a)
    print(f'{way:12s} neighbours late {nh/nt:.2f} | inner far {hit/tot:.2f} | where the average feeling is wrong {dh/max(1,dt):.2f} ({dt/tot:.2f} of them)',flush=True)
