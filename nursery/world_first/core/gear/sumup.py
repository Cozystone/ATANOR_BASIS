import sys,numpy as np
R={}
for l in sys.stdin:
    p=l.split()
    for a,b in zip(p[1::2],p[2::2]): R.setdefault(a,[]).append(float(b))
n=len(next(iter(R.values())))
print(n,'births')
for a,v in R.items(): v=np.array(v); print(f'{a:10s} median {np.median(v):8.3f}   lowest {v.min():8.3f}   highest {v.max():8.3f}   lowest/highest tenth {np.quantile(v,.1):8.3f} {np.quantile(v,.9):8.3f}')
