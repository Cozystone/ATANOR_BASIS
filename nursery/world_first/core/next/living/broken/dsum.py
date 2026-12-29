import sys,numpy as np
for f in sys.argv[1:]:
    R={}; order=[]
    for l in open(f):
        p=l.split(); way=p[2]; d={k:float(x) for k,x in zip(p[3::2],p[4::2])}
        if way not in R: R[way]={}; order.append(way)
        R[way][int(p[0])]=d
    print('==',f,'births',len(R[order[0]]))
    b={s:R['own'][s]['after1'] for s in R['own']} if 'own' in R else None
    for way in order:
        S=sorted(R[way]); g=lambda k:np.array([R[way][s][k] for s in S]); a=g('after1'); n=len(S)
        x='%-8s time: newest %.3f other tunes %.3f hiss %.3f quiet %.3f (last tenth %.3f) stays %5.0f | settled when it has been there for 1 renewal %.3f (%.3f), 2 %.3f, 3 %.3f, 4 %.3f | 1st half %.3f 2nd half %.3f'%(way,g('newest').mean(),g('rest').mean(),g('hiss').mean(),g('quiet').mean(),g('lastquiet').mean(),g('stays').mean(),a.mean(),a.std(ddof=1)/n**.5,g('after2').mean(),g('after3').mean(),g('after4').mean(),g('firsthalf').mean(),g('secondhalf').mean())
        if b and way!='own': q=np.array([b[s] for s in S])-a; x+=' | own-this %+.3f (%.3f) own better in %d'%(q.mean(),q.std(ddof=1)/n**.5,(q>0).sum())
        print(x)
