import json,glob,os
F=dict(A=.61,P=.34,R=.52,N=.69,K=.52,G=.5,D=0); st={1:105,41:60,42:60}
def g(e,k): return e['hidden_fed'][k]-max(e['hidden_fed_wiped'][k],F[k]) if k!='H' else e['hidden']['H']-max(e['hidden_silent']['H'],e['hidden_swapped']['H'])
for s in st:
    f=f'out/infthen-hebb_ADGHKNPR_{s}.json'
    if not os.path.exists(f): continue
    H=json.load(open(f)); print(s,f"{(H[-1]['u']-st[s])*.008192:.1f}M in all rooms, {len(H)} exams | passed twice:",''.join(k for k in 'ADGHKNPR' if len(H)>1 and min(g(e,k) for e in H[-2:])>=.15))
    for k in 'ADGHKNPR': print('   ',k,' '.join(f"{e['hidden_fed'][k]:.2f}" for e in H[-9:]),'| gap',f"{g(H[-1],k):+.2f}")
