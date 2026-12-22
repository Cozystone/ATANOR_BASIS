import json,glob
FL=dict(K=.52,N=.69,J=.5,A=.66,S=.54,F=.5,G=.5,M=.73,R=.52)
gap=lambda e,k: e['hidden_fed'][k]-max(e['hidden_fed_wiped'][k],FL.get(k,0)) if k!='H' else e['hidden']['H']-max(e['hidden_silent']['H'],e['hidden_swapped']['H'])
for f in sorted(glob.glob('out/infwide-*.json')+glob.glob('out/infno?-*KN*.json')+glob.glob('out/infno?-*HKPR*.json')+glob.glob('out/infno?-*GHNPR*.json')+glob.glob('out/infno?-*HKNP_*.json')):
    for e in json.load(open(f))[-3:]: print(f[7:-5],e['u'],' '.join(f"{k}{e['hidden_fed'][k]:.2f}({gap(e,k):+.2f})" for k in e['hidden_fed']))
