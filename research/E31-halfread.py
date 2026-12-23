"""Eight-room infants that set out from Aunit81-83: G and the change in the other seven, against lives in G since.   python halfread.py TAG START"""
import json,sys
t,u0=sys.argv[1],int(sys.argv[2])
for s in (81,82,83):
    b=json.load(open(f'out/keep/infall-unit_ADGHKNPR_{s}.json'))[-3:]; base={k:sum(e['hidden_fed'][k] for e in b)/3 for k in 'ADGHKNPR'}
    for e in json.load(open(f'out/inf{t}-unit_ADGHKNPR_{s}.json')): h=e['hidden_fed']; print(t,s,'G lives +',round((e['u']-u0)*4096/1e6,2),'G',h['G'],'| others mean',round(sum(h[k]-base[k] for k in 'ADHKNPR')/7,3),{k:round(h[k]-base[k],2) for k in 'ADHKNPR'})
