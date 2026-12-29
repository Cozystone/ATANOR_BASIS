import sys,numpy as np
for f in sys.argv[1:]:
    R=[]
    for l in open(f):
        p=l.split(); R.append({a:float(b) for a,b in zip(p[1:17:2],p[2:17:2])})
    a=[d for d in R if d['plays']>=40]; v=lambda k:np.array([d[k] for d in a]); s=v('share'); st=v('stay'); bk=v('back')
    print('%-12s births %d plays %.0f | first quarter %.2f | last half: knowable share mean %.3f (error %.3f) median %.2f, births above .5: %d, at .95 or more: %d, at .05 or less: %d | stay %.2f back %.2f | knows them %.2f'%(f,len(a),np.median(v('plays')),v('first').mean(),s.mean(),s.std(ddof=1)/len(s)**.5,np.median(s),(s>.5).sum(),(s>=.95).sum(),(s<=.05).sum(),st[st>=0].mean(),bk[bk>=0].mean(),v('knows').mean()))
