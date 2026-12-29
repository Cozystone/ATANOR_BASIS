import sys,numpy as np
# reads lines "seed key val key val of val ..." and prints means
for f in sys.argv[1:]:
    R=[]
    for l in open(f):
        p=l.split()
        if len(p)<5: continue
        d={}; i=1
        while i<len(p)-1:
            try: d[p[i]]=float(p[i+1])
            except ValueError: i+=1; continue
            if i+3<len(p) and p[i+2]=='of': d[p[i]+'_of']=float(p[i+3]); i+=4
            else: i+=2
        R.append(d)
    if not R: print(f,'empty'); continue
    v=lambda k:np.array([d.get(k,np.nan) for d in R])
    print('%-26s n %d plays %4.0f | known %.2f (err %.2f) of %.0f, inside %.3f, hard %.2f of %.1f, share good %.2f'%(f,len(R),np.median(v('plays')),v('known').mean(),v('known').std(ddof=1)/len(R)**.5,v('known_of').mean(),v('inside').mean(),v('hard').mean(),v('hard_of').mean(),v('good').mean()))
