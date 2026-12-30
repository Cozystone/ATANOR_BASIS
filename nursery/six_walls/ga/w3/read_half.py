import re, sys; sys.stdout.reconfigure(encoding='utf-8')
d = {}; key = None
for l in open(sys.argv[1], encoding='utf-8'):
    m = re.match(r'== (\S+) (\S+) fade (\d)', l)
    if m: key = m.groups(); d[key] = {}; continue
    m = re.match(r'\s*(.*?): wholeness, second half ([\d.]+), first grab right where he had spoken ([\d.]+)', l)
    if m and key: d[key][m.group(1).split('BREAK')[-1].strip()] = (float(m.group(2)), float(m.group(3)))
print(sorted({w for v in d.values() for w in v}))
for v in ('X=0', 'CHAT=.5', 'CHAT=1', 'TWIN=1', 'LIE=.33'):
    print(v)
    for b in ('4286', '4283', '4284', '4285'):
        x, y = d.get((b, v, '0'), {}), d.get((b, v, '1'), {}); print('  ', b, ' | '.join(f'{w} {q[0]:.3f} {q[1]:.2f}' for w, q in x.items()), ' || faded', ' | '.join(f'{w} {q[0]:.3f} {q[1]:.2f}' for w, q in y.items()))
