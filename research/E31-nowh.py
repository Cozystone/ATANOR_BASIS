import json,glob
base={1:dict(A=.813,D=.340,P=.695,V=.595,H=.773,K=.88,N=.919,R=.945),2:dict(A=.787,D=.445,P=.702,V=.621,H=.773,K=.557,N=.878,R=.867),3:dict(A=.756,D=.436,P=.691,V=.627,H=.827,K=.567,N=.884,R=.884)}
for s in (1,2,3):
    H=json.load(open(f'out/infhungry-hebb_ADHKNPRV_{s}.json')); m={k:sum(e['hidden_fed'][k] for e in H[-3:])/len(H[-3:]) for k in base[s]}
    print(s,f"{(H[-1]['u']-814)*.008192:.1f}M more, {len(H)} exams |",' '.join(f"{k} {base[s][k]:.2f}>{m[k]:.2f}({m[k]-base[s][k]:+.2f})" for k in 'ADPVHKNR'),'| last',{k:H[-1]['hidden_fed'][k] for k in 'ADPV'})
for f in sorted(glob.glob('out/infhungry-hebb_PV*.json')): H=json.load(open(f)); print('PV',[(e['hidden_fed']['V'],e['hidden_fed']['P']) for e in H])
for f in sorted(glob.glob('out/infbrief-hebb_Z_[567].json')+glob.glob('out/infagain-gru*.json')):
    H=json.load(open(f)); r=f.split('_')[-2]; print(f[7:-5],[(round(e['u']*.002048,1),e['hidden_fed'][r]) for e in H][-6:],'wiped',H[-1]['hidden_fed_wiped'][r],'alive',H[-1]['hidden_alive'][r],H[-1]['paces'])
