import json
o={1:105,41:60,42:60}; f=lambda t,ks,s,q: [((e['u']-o[s])*.008192,e['hidden_fed'][q]) for e in json.load(open(f'out/inf{t}-hebb_{ks}_{s}.json'))]
def last3(H): i=next(i for i,(a,_) in enumerate(H) if a>=2.5); return round(H[i][0],2),round(sum(x for _,x in H[i-2:i+1])/3,3)
for s in o: a=last3(f('then','ADGHKNPR',s,'G')); b=last3(f('pays','ADHKNPRW',s,'W')); print(s,'then',a,'pays',b,'difference',round(b[1]-a[1],3))
