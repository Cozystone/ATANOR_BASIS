"""gate 3 by its first line, one brain in all eight rooms (12-26): python gates/one3.py N SHEET GIFTS FILE..   width = above the floor or above itself wiped (H: above silent and swapped); the line is .15"""
import sys; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, plain_5 as J
n,sheet,op=map(int,ARG[:3]); F=ARG[3:]; p=J.load(F); ok=torch.ones(len(F),dtype=torch.bool); f=lambda x:' '.join('%6.3f'%v for v in x.tolist())
with torch.no_grad():
    for k in 'ADGHKNPR':
        a,b,w=J.exam(p,k,n*(4 if k=='G' else 1),sheet,op)[k]; a,b,w=(torch.as_tensor(x).float().cpu() for x in (a,b,w)); ok&=w>=.15; print(k,'score',f(a),'| below',f(b),'| width',f(w),flush=True)
print('all eight by birth',ok.tolist())
