"""(12-30, seat 기억, wall 6) From the map of eight new kinds (signal_map2.pt): how much does the speed found on 1, 2, .. new kinds serve the next one?  First order, nothing is learnt here."""
import torch, itertools, random, sys, os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
Z=torch.load('signal_map2.pt'); S={k:{a:b.double() for a,b in s.items()} for k,s in Z['S'].items()}; F=Z['F'].double(); used=F>0; eps=Z['eps']; NEW=[k for k in S if k!='old']; P=len(F)
vp={k:(S[k]['var']+S['old']['var'])/8+(.5*(S[k]['m']+S['old']['m']))**2+1e-30 for k in NEW}
sh=torch.load('shapes.pt'); row=sh['row']; nr=int(row.max())+1
aF=1/(F+eps)
def summ(x,G,n): return torch.zeros(n,dtype=torch.float64).index_add_(0,G[used],x[used])
def eff(k,al): return float((al*S[k]['test'])[used].sum()/(al**2*vp[k]*F)[used].sum().sqrt())
one=torch.arange(P)
def parts(x,G,n,a): return summ(a*S[x]['fit'],G,n),summ(a**2*vp[x]*F,G,n)
C={}
for x in NEW:
    for g,(G,n) in dict(row=(row,nr),link=(one,P)).items(): C[x,g]=parts(x,G,n,aF)
def shape(src,g):      # what a life that met the kinds in src would have gathered: agreement and shaking summed over all it lived
    N=sum(C[x,g][0] for x in src); D=sum(C[x,g][1] for x in src); r=(N/D.clamp(min=1e-30)).clamp(min=0); return r[row if g=='row' else one]
ad={k:eff(k,1/vp[k].sqrt()) for k in NEW}
print('one source (row) -> column = the next new kind; against Adam = 1'); print('      '+' '.join(f'{k:>5s}' for k in NEW))
for x in NEW: print(f'  {x}   '+' '.join('  -  ' if x==k else '%5.2f'%(eff(k,aF*shape([x],'row'))/ad[k]) for k in NEW))
random.seed(1); print('met before | F alone at 0 | row: mean, least over targets | link')
for n in range(0,8):
    r,l=[],[]
    for k in NEW:
        o=[x for x in NEW if x!=k]; sets=list(itertools.combinations(o,n)); random.shuffle(sets)
        for s in sets[:12]: r.append(eff(k,aF*(shape(s,'row') if n else 1))/ad[k]); l.append(eff(k,aF*(shape(s,'link') if n else 1))/ad[k])
    print(n,'| row %.2f %.2f | link %.2f %.2f'%(sum(r)/len(r),min(r),sum(l)/len(l),min(l)))
