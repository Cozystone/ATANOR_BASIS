import re,sys,collections
D=collections.defaultdict(list)
for l in open(sys.argv[1]):
    if l.startswith('BROKE'): print(l.strip()); continue
    m=re.match(r'LATER (\S+) how (\S+) (\S+) N (\d+) born (\S+) seed (\d+) \| day (\S+) \| stayed (\S+) \| new regular (\S+) \(heard (\d+) times\) \| gone (\S+)',l)
    if m: g=m.groups(); D[(g[1],g[0],g[2],g[3],g[4])].append((float(g[6]),float(g[7]),float(g[8]),int(g[9]),float(g[10])))
for k in sorted(D):
    v=D[k]; days=sorted({r[0] for r in v}); out=[]
    for d in days:
        r=[x for x in v if x[0]==d]; n=len(r); a=lambda i:sum(x[i] for x in r)/n
        if d in (-.4,0,.6,1,2.6,3,6.6,7,13.6,14,29.6,30): out.append(f'{d:+g}: {a(1):.2f}/{a(2):.2f}/{a(4):.2f}'+('' if n==8 else f'({n})'))
    print(f'how {k[0]} forget {k[1]} {k[2]} age {k[4]} | stayed/new regular/gone | '+'  '.join(out))
