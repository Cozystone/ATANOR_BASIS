"""Room P, never lived in. How does the choice improve inside the life, and against what? Exam form (a relation direction never used in rearing), fed, sheet 77, 3000 lives. right among three, by fifths of the life; wiped memory; and two simple hands on the same lives: the thing most like the best felt so far / a straight line fitted to every touch.   python neverP.py CHECKPOINT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(4); f=sys.argv[1]; n=3000; K=I.K; out=[]
cut=lambda ok,new:' '.join(f'{float(ok[a:b][new[a:b]].float().mean()):.2f}' for a,b in ((0,4),(4,12),(12,24),(24,40),(40,64)))
if f!='hands':
    p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True,map_location='cpu').items() if k!='eye'}
    for wipe in (False,True):
        I.Base.floor=.2; Z=F.live('hebb',p,[{'P':n}],torch.Generator().manual_seed(77),True,reset=wipe); I.Base.floor=0.; new=torch.zeros(64,n,dtype=torch.bool); new[::4]=True; out.append(('wiped ' if wipe else 'lived ')+cut(Z[9][0]>0,new))
else:
    for way in ('line','nearest'):
        I.Base.floor=.2; g=torch.Generator().manual_seed(77); W=I.WORLDS['P'](n,g,True); I.Base.floor=0.; i=torch.arange(n); X=[];Y=[];ok=torch.zeros(64,n,dtype=torch.bool); A=torch.eye(I.D).expand(n,I.D,I.D)*.3; b=torch.zeros(n,I.D)
        for t in range(64):
            W.sense(); L=W.look
            if way=='line': sc=(L*torch.linalg.solve(A,b[...,None])[...,0][:,None]).sum(2)
            else: sc=torch.zeros(n,K) if not X else (torch.stack(Y,1)[:,None]*(-((L[:,:,None]-torch.stack(X,1)[:,None])**2).sum(3)*2).softmax(2)).sum(2)
            a=(sc+torch.rand(n,K,generator=g)*1e-4).argmax(1); ok[t]=a==W.best; x,y=L[i,a],W.v[i,a]; A=A+x[:,:,None]*x[:,None]; b=b+x*y[:,None]*10; X.append(x); Y.append(y); W.step(a)
        new=torch.zeros(64,n,dtype=torch.bool); new[::4]=True; out.append(way+' '+cut(ok,new))
print(f"{f:9s}",' | '.join(out),flush=True)
