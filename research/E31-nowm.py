import json,glob
h={s:json.load(open(f'out/infhungry-hebb_ADHKNPRV_{s}.json'))[-3:] for s in (1,2,3)}; F=dict(A=.61,P=.34,R=.52,N=.69,K=.52,V=.5,D=0)
def g(e,k): return e['hidden_fed'][k]-max(e['hidden_fed_wiped'][k],F[k]) if k!='H' else e['hidden']['H']-max(e['hidden_silent']['H'],e['hidden_swapped']['H'])
for s in (1,2,3):
    H=json.load(open(f'out/infmild-hebb_ADHKNPRV_{s}.json')); n=min(3,len(H)); b={k:sum(e['hidden_fed'][k] for e in h[s])/3 for k in 'ADHKNPRV'}
    print(s,f"{(H[-1]['u']-1110)*.008192:.1f}M more, {len(H)} exams |",' '.join(f"{k} {b[k]:.2f}>{sum(e['hidden_fed'][k] for e in H[-n:])/n:.2f}" for k in 'ADHKNPRV'),'| gaps ok twice:',''.join(k for k in 'ADHKNPRV' if len(H)>1 and min(g(e,k) for e in H[-2:])>=.15),'| A by exam',[e['hidden_fed']['A'] for e in H])
for f in sorted(glob.glob('out/infturnb-gru_A_1?.json')+glob.glob('out/infalone-hebb_W_3?.json')+glob.glob('out/infpure-gru_Z_1?.json')):
    H=json.load(open(f)); r=f.split('_')[-2]; print(f[7:-5],[(round(e['u']*.002048,1),e['hidden_fed'][r],e['hidden_fed_wiped'][r]) for e in H][-6:],H[-1].get('paces',''))
