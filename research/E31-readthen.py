import json
F=dict(A=.61,P=.34,R=.52,N=.69,K=.52,G=.5,D=0); g=lambda e,k: e['hidden_fed'][k]-max(e['hidden_fed_wiped'][k],F[k]) if k!='H' else e['hidden']['H']-max(e['hidden_silent']['H'],e['hidden_swapped']['H'])
for s,o in ((1,105),(41,60),(42,60)):
    H=json.load(open(f'out/infthen-hebb_ADGHKNPR_{s}.json')); at=next(i for i,e in enumerate(H) if (e['u']-o)*.008192>=3.0); T=H[at-2:at+1]
    print(s,'at',round((H[at]['u']-o)*.008192,2),'M  G last three',[round(e['hidden_fed']['G'],3) for e in T],'mean',round(sum(e['hidden_fed']['G'] for e in T)/3,3),'| latest three mean',round(sum(e['hidden_fed']['G'] for e in H[-3:])/3,3),'| passed twice',''.join(k for k in 'ADGHKNPR' if min(g(e,k) for e in T[-2:])>=.15))
