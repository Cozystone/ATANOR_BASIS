"""ycomp.py FILE... : long lives side by side, medians over births, by day and by way of living"""
import re,sys,numpy as np
R={}
for n,fn in enumerate(sys.argv[1:]):
    tag=fn if 'D' in fn else ''
    for l in open(fn,encoding='utf-8',errors='replace'):
        m=re.match(r'mode (\d) seed (\d+) day (\S+) \| familiar fancy (\S+) hand (\S+) \| new fancy (\S+) hand (\S+) \| never fancy (\S+) hand (\S+) \| level (\S+) (\S+) \| quiet passed (\S+) loud (\S+)(?: \| fancysame (\S+) (\S+))?',l)
        if not m: print('ODD',l.strip()); continue
        g=[float(x) if x else float('nan') for x in m.groups()]; R.setdefault((g[2],(int(g[0]),'final form' if tag else '')),{})[g[1]]=g[3:]
nm={0:'old loop',2:'old, nothing changes in the quiet',3:'old, notices before it learns',1:'ring',4:'ring, hand tied in every quiet minute'}
for d in sorted({k[0] for k in R}):
    for m in sorted({k[1] for k in R if k[0]==d}):
        v=np.array(list(R[(d,m)].values())); q=np.median(v,0); print(f'day {d:5g} {nm[m[0]]+" "+m[1]:36s} {len(v):3d}  familiar fancy {q[0]:.3f} hand {q[1]:.3f}  new {q[2]:.3f} {q[3]:.3f}  never {q[4]:.3f}  | lowest familiar {v[:,0].min():.2f} {v[:,1].min():.2f} new {v[:,2].min():.2f} {v[:,3].min():.2f} | level {v[:,6].min():.2f}..{v[:,7].max():.2f} passed {q[8]:.3f} | in fancy over the same looks {q[10]:.3f} {q[11]:.3f}')
