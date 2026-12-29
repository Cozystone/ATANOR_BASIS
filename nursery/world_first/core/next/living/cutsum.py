import sys,numpy as np
for f in sys.argv[1:]:
    R={}; print('==',f)
    for l in open(f):
        p=l.split()
        for a,b in zip(p[1::2],p[2::2]):
            v=float(b.replace('(ind)','')) if 'nan' not in b else float('nan'); R.setdefault(a,[]).append(v)
    for a in R: v=np.array(R[a]); v=v[~np.isnan(v)]; print('%-18s births %d mean %.4f median %.4f lowest %.4f highest %.4f'%(a,len(v),v.mean(),np.median(v),v.min(),v.max()))
