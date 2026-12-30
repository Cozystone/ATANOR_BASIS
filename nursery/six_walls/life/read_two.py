"""childhood in two counts (nursery/night/strict/two_counts.py): what each brain lost or won against its own birth.   read_two.py FILE"""
import re, sys
R = {}; f0 = sys.argv[1]
for l in open(f0, encoding='utf-8'):
    m = re.match(r'(\S+) copy (\d+) \| (.*) \| mean right (\S+) knows (\S+)', l)
    if m: R.setdefault(m[1], {})[int(m[2])] = ({q.split()[0]: tuple(float(x) for x in re.match(r'(\S+)/([\d.]+)\(', q.split(' ', 1)[1]).groups()) for q in re.findall(r'\S \S+\(r[^)]*\)', m[3])}, float(m[4]), float(m[5]))
B = ['snap/RJm_%s_u300' % x for x in ('4286', '4283', '4284', '4285')]; N = ['child', '4283', '4284', '4285']; W = ['whole', 'still', 'lot', 'deaf']
for f in R:
    if f in B: continue
    print('==', f, '| what childhood lost or won against birth: right ; knows | the worst room by each | room J (knows)')
    for k in sorted(R[f]):
        b = R[B[k // 4 if len(R[f]) > 4 else 0]][0]; r = R[f][k]; d = {q: (r[0][q][0] - b[0][q][0], r[0][q][1] - b[0][q][1]) for q in b[0]}; w0, w1 = min(d, key=lambda q: d[q][0]), min(d, key=lambda q: d[q][1])
        print(f"{N[k // 4]:6s}{W[k % 4]:6s} | {r[1] - b[1]:+.3f} ; {r[2] - b[2]:+.3f} | {w0} {d[w0][0]:+.2f} ; {w1} {d[w1][1]:+.2f}" + (f" | J {r[0]['J'][1] - b[0]['J'][1]:+.2f}" if 'J' in b[0] else ''))
