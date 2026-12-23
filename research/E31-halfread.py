import json
for s in (81,82,83):
    b=json.load(open(f'out/keep/infall-unit_ADGHKNPR_{s}.json'))[-3:]; base={k:sum(e['hidden_fed'][k] for e in b)/3 for k in 'ADGHKNPR'}
    for e in json.load(open(f'out/infhalf-unit_ADGHKNPR_{s}.json')): h=e['hidden_fed']; print(s,'u',e['u'],'G lives +',round((e['u']-370)*4096/1e6,2),'G',round(base['G'],2),'->',h['G'],'| others mean change',round(sum(h[k]-base[k] for k in 'ADHKNPR')/7,3),{k:round(h[k]-base[k],2) for k in 'ADHKNPR'})
