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
    print('%-24s n %d | known %.2f (%.2f) med %.0f of %.0f inside %.3f (%.3f) hard %.2f of %.0f | good %.2f late %.2f keptgood %.2f keptbad %.3f silent %.2f'%(f.split('/')[-1],len(R),v('known').mean(),v('known').std(ddof=1)/len(R)**.5,np.median(v('known')),v('known_of').mean(),v('inside').mean(),v('inside').std(ddof=1)/len(R)**.5,v('hard').mean(),v('hard_of').mean(),v('good').mean(),v('lategood').mean(),v('keptgood').mean(),v('keptbad').mean(),v('silent').mean()))
