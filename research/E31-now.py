import json,glob
for f in sorted(glob.glob('out/infbundle-*.json')+glob.glob('out/inffirst2-*.json')+glob.glob('out/infwideb-*.json')):
    H=json.load(open(f)); B=8192 if 'bundle' in f else 2048; R=f.split('_')[-2]; W=H[-1]['hidden_fed_wiped']
    print(f[7:-5],'G',[(round(e['u']*B/1e6,2),e['hidden_fed']['G']) for e in H][-9:]); print('     ',' '.join(f"{k}{H[-1]['hidden_fed'][k]:.2f}({W[k]:.2f})" for k in R))
for f in sorted(glob.glob('out/infbrief-hebb_Z_[567].json')+glob.glob('out/infagain-*.json')):
    H=json.load(open(f)); r=f.split('_')[-2]; print(f[7:-5],[(round(e['u']*.002048,1),e['hidden_fed'][r]) for e in H][-6:],'wiped',H[-1]['hidden_fed_wiped'][r],'alive',H[-1]['hidden_alive'][r],H[-1]['paces'])
