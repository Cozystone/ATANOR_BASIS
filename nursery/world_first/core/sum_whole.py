import re,sys,collections
D=collections.defaultdict(list)
for f in sys.argv[2:]:
    for l in open(f):
        if l.startswith('BROKE'): print(l.strip()); continue
        m=re.match(r'WHOLE N (\d+) back (\S+) law (\S+) twin (\d) feel (\S+) move (\d+) seed (\d+) \| day (\d+) (\S+) \| familiar (\S+) worst (\S+) \| brand-new (\S+) \| limb first minute (\S+) most (\S+), last minute (\S+) most (\S+) \((\d+) turns, day (\d+) of this limb\) \| first (?:minute|20 s) of the first turn (\S+) most (\d)(?:, yesterday.s limb (\S+))? \| level (\S+) (\S+)',l)
        if m: g=m.groups(); D[(int(g[0]),g[1],g[2],g[3],g[4],g[5],int(g[7]),g[8])].append([float(x) for x in g[9:16]]+[int(g[17])]+[float(g[21]),float(g[22]),float(g[18]),float(g[19]),float(g[20] or 0)])
days=[int(x) for x in sys.argv[1].split(',')]
for k in sorted(D,key=lambda k:(k[0],k[1],k[2],k[3],k[4],k[6],k[7]=='evening')):
    if k[6] not in days: continue
    v=D[k]; a=[sum(c)/len(v) for c in zip(*v)]
    print(f'N {k[0]} back {k[1]} law {k[2]} twin {k[3]} feel {k[4]} move {k[5]} | day {k[6]} {k[7]:7s} lives {len(v)} | familiar {a[0]:.2f} (worst {a[1]:.2f}) | brand-new {a[2]:.2f}'+(f' | tied limb, day {a[7]:.0f} of it: first minute {a[3]:.2f} most {100*a[4]:.0f}%, last {a[5]:.2f} most {100*a[6]:.0f}% ; very first moments of the day {a[10]:.2f} most {100*a[11]:.0f}%, yesterday\'s limb {a[12]:.2f}' if k[7]=='evening' else '')+f' | level {min(r[8] for r in v):.2f}..{max(r[9] for r in v):.2f}')
