import numpy as np, sys
for f in sys.argv[1:]:
    R={}
    for l in open(f):
        p=l.split(); R.setdefault(p[2],{})[int(p[0])]={a:float(b) for a,b in zip(p[3::2],p[4::2])}
    S=sorted(R['own']); g=lambda w,k:np.array([R[w][s][k] for s in S]); d=g('own','new')-g('lot','new')
    print('%-24s new own %.3f lot %.3f %+.3f in %d | teeth own %.3f max %.3f | time new %.2f old %.2f unk %.2f'%(f,g('own','new').mean(),g('lot','new').mean(),d.mean(),(d>0).sum(),g('own','teeth').mean(),g('own','teeth').max(),g('own','tnew').mean(),g('own','told').mean(),g('own','thiss').mean()))
