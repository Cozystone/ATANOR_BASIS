"""The sixteen rooms of childhood, same dice for every brain.  python tmp/oldrooms.py NAME=PATTERN ..  (SEED in the pattern)"""
import sys, os; ARG=sys.argv[1:]; sys.path[:0]=[os.environ.get('NETDIR','fast9'),'.']; sys.argv=['x','-']
import torch, anyroom as Y; E=Y.E; C='yIL892ADGHKNPRJm'; S=(4283,4284,4285,4286); base=None
for x in ARG:
    n,pt=x.split('=')
    with torch.no_grad(): a=Y.lives(E.named(E.load([pt.replace('SEED',str(s)) for s in S])),[(k,600) for k in C],1901858568,515151,True,floors=(.2,))
    z=torch.stack([a[k][0] for k in C]); base=z if base is None else base; d=z-base; print(f'{n:8s} mean',' '.join('%.3f'%v for v in z.mean(0)),'| change',' '.join('%+.3f'%v for v in d.mean(0)),'| worst room',' '.join('%s%+.2f'%(C[int(d[:,m].argmin())],float(d[:,m].min())) for m in range(4)),flush=True)
