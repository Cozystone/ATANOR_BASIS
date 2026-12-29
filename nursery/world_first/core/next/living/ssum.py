import sys,numpy as np
only=None
if sys.argv[1].startswith('ways='): only=sys.argv[1][5:].split(','); sys.argv.pop(1)
for f in sys.argv[1:]:
    R={}; order=[]
    for l in open(f):
        p=l.split(); way=p[2]; d=dict(zip(p[3::2],p[4::2])); d={k:float(x) for k,x in d.items()}
        if way not in R: R[way]={}; order.append(way)
        R[way][int(p[0])]=d
    print('==',f,'births',len(R[order[0]]))
    base={s:R['own'][s]['setnew'] for s in R['own']} if 'own' in R else None
    for way in order:
        if only and way not in only: continue
        S=sorted(R[way]); g=lambda k:np.array([R[way][s][k] for s in S]); n=len(S); sn=g('setnew')
        x='%-9s new %.2f old %.2f hiss %.2f quiet %.2f | stays %4.0f/%4.0f/%4.0f | push %+.2f/%+.2f/%+.2f | NEW settled %.3f (%.3f) knew %.2f now %.2f | OLD settled %.3f kold %.2f now %.2f | dS %.3f'%(way,g('tnew').mean(),g('told').mean(),g('thiss').mean(),g('quiet').mean(),g('lnew').mean(),g('lold').mean(),g('lhiss').mean(),g('pnew').mean(),g('pold').mean(),g('phiss').mean(),sn.mean(),sn.std(ddof=1)/n**.5,g('knew').mean(),g('nownew').mean(),g('setold').mean(),g('kold').mean(),g('nownold').mean(),g('dS').mean())
        if base and way!='own' and all(s in base for s in S):
            q=np.array([base[s] for s in S])-sn; x+=' | own-this %+.3f (%.3f) own better in %d'%(q.mean(),q.std(ddof=1)/n**.5,(q>0).sum())
        print(x)
