import json,os
F=dict(A=.61,P=.34,R=.52,N=.69,K=.52,G=.5,W=.5,D=0); st={1:105,41:60,42:60}
def g(e,k): return e['hidden_fed'][k]-max(e['hidden_fed_wiped'][k],F[k]) if k!='H' else e['hidden']['H']-max(e['hidden_silent']['H'],e['hidden_swapped']['H'])
for s in st:
    for t,ks in (('then','ADGHKNPR'),('pays','ADHKNPRW')):
        f=f'out/inf{t}-hebb_{ks}_{s}.json'
        if not os.path.exists(f): continue
        H=json.load(open(f)); q='W' if 'W' in ks else 'G'; print(f"{s:2d} {t} {(H[-1]['u']-st[s])*.008192:.1f}M | inference",' '.join(f"{e['hidden_fed'][q]:.2f}" for e in H),'| last',' '.join(f"{k} {H[-1]['hidden_fed'][k]:.2f}" for k in 'ADHKNPR'),'| passed twice:',''.join(k for k in ks if len(H)>1 and min(g(e,k) for e in H[-2:])>=.15))
