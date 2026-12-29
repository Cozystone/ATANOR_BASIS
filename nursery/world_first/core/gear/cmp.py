"""cmp.py FILE... : the same exam on several forms, medians (lowest..highest)"""
import sys,numpy as np
def T(f):
    R={}
    for l in open(f):
        p=l.split()
        for a,b in zip(p[1::2],p[2::2]): R.setdefault(a,[]).append(float(b))
    return R
X=[T(f) for f in sys.argv[1:]]; print(' '*17+' '.join('%-30s'%f for f in sys.argv[1:]))
for k in X[-1]: print('%-17s'%k+' '.join('%8.3f (%8.3f..%8.3f)  '%(np.median(x[k]),min(x[k]),max(x[k])) if k in x else ' '*30 for x in X))
