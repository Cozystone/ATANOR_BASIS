import sys,numpy as np
for f in sys.argv[1:]:
    R={}
    for l in open(f):
        if 'BROKE' in l: print(f,l.strip()); continue
        p=l.split(); d=dict(zip(p[0::2],p[1::2])); R.setdefault(float(d['day']),[]).append(d)
    for day in sorted(R): print('%-14s day %5g'%(f,day),len(R[day]),' '.join('%s %.3f (%.2f)'%(k,np.median([float(x[k]) for x in R[day]]),min(float(x[k]) for x in R[day])) for k in R[day][0] if k not in('seed','day')))
