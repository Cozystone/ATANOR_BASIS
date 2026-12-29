import sys,numpy as np
for f in sys.argv[1:]:
    R={}
    for l in open(f):
        p=l.split('|')[0].split()
        for a,b in zip(p[1::2],p[2::2]): R.setdefault(a,[]).append(float(b))
    print('%-14s'%f,len(R['plays']),' '.join('%s %.2f/%.2f'%(k,np.mean(v),np.median(v)) if k!='plays' else 'plays %.0f (%.0f)'%(np.median(v),min(v)) for k,v in R.items()))
