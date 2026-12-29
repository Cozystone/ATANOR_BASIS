import re,sys,numpy as np
R={}
for l in open(sys.argv[1],encoding='utf-8',errors='replace'):
    m=re.match(r'mode (\d) seed (\d+) day (\S+) \| familiar fancy (\S+) hand (\S+) \| new fancy (\S+) hand (\S+) \| never fancy (\S+) hand (\S+) \| level (\S+) (\S+) \| quiet passed (\S+) loud (\S+)',l)
    if not m: print(l.strip()); continue
    g=[float(x) for x in m.groups()]; R.setdefault((g[2],g[0]),[]).append(g[3:])
for k in sorted(R):
    v=np.array(R[k]); print('day',k[0],'mode',int(k[1]),len(v),'| median fam fan/hand %.3f %.3f new %.3f %.3f never %.3f %.3f level %.2f..%.2f passed %.3f loud %.2f'%tuple(np.median(v,0)),'| lowest fam %.2f %.2f new %.2f %.2f'%tuple(v.min(0)[:4]))
