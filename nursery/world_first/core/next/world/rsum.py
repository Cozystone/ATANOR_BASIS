import sys,numpy as np
for f in sys.argv[1:]:
    R=[]
    for l in open(f):
        p=l.split()
        if len(p)<10: continue
        d={}; i=1
        while i<len(p)-1:
            try: d[p[i]]=float(p[i+1])
            except ValueError: i+=1; continue
            if i+3<len(p) and p[i+2]=='of': d[p[i]+'_of']=float(p[i+3]); i+=4
            else: i+=2
        R.append(d)
    if not R: print(f,'empty'); continue
    v=lambda k:np.array([d.get(k,np.nan) for d in R])
    print('%-28s n %d | known %.2f (%.2f) med %.0f of %.0f inside %.2f hard %.2f | good %.2f far %.2f near %.2f stray %.2f silent %.2f distinct %.0f late %.0f'%(f.split('/')[-1],len(R),v('known').mean(),v('known').std(ddof=1)/len(R)**.5,np.median(v('known')),v('known_of').mean(),v('inside').mean(),v('hard').mean(),v('good').mean(),v('far').mean(),v('near').mean(),v('stray').mean(),v('silent').mean(),v('distinct').mean(),v('late').mean()))
