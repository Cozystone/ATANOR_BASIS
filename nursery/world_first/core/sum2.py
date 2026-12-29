import re,sys,collections
D=collections.defaultdict(list); B=collections.Counter()
for l in open(sys.argv[1]):
    if l.startswith('BROKE'): B[l.split('how')[1].split('day')[0]+l.split('lam ')[1].split()[0]]+=1; continue
    m=re.match(r'(\S+) (\S+) how (\S+) open (\S+) N (\d+) seed (\d+) day (\S+) \| familiar (\S+) (\S+) worst (\S+) \| last (\S+) (\S+) \| never (\S+) (\S+) \| learnt (\S+) then (\S+) \| level (\S+) (\S+) \| wire (\S+) sure (\S+)',l)
    if m: g=m.groups(); D[(g[2],g[0],g[3],g[4],float(g[6]))].append([float(x) for x in g[7:]])
days=[float(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else None
for k in sorted(D,key=lambda k:(k[4],k[0],float(k[1]),float(k[2]),k[3])):
    if days and k[4] not in days: continue
    v=D[k]; n=len(v); a=[sum(c)/n for c in zip(*v)]; print(f'day {k[4]:g} how {k[0]} forget {k[1]} open {k[2]} N {k[3]} | lives {n} | familiar {a[1]:.3f} (worst tune {a[2]:.2f}, lowest life {min(r[1] for r in v):.2f}) | last new {a[4]:.2f} | brand-new then {a[8]:.3f} (lowest life {min(r[8] for r in v):.2f}) | never {a[6]:.2f} | looks to learn {a[7]:.0f} | level {min(r[9] for r in v):.2f}..{max(r[10] for r in v):.2f} | wire {max(r[11] for r in v):.1f} sure {max(r[12] for r in v):.0f}')
for k in B: print('BROKE',k,B[k])
