"""the pace exam of a rearing's own log, arm by arm and age by age: (score at 4 looks a second or uneven, whichever is worse) minus (score at one a second)   python tmp/pacecurve.py OUTFILE TAG BIRTHS(comma) ROOMS AGES(comma)"""
import sys, re; f, tag, bs, rooms, ages = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4], [int(x) for x in sys.argv[5].split(',')]
D = {}
for l in open(f, encoding='utf-8', errors='replace'):
    m = re.match(r'\d\d:\d\d (\w+?)_+(?:ADGHKNPR_)?(\d+)\s+(\d+) ', l)
    if not m or m[1] != tag or 'paces' not in l: continue
    one = {k: float(v) for k, v in re.findall(r'\| ([A-Z]) (\d\.\d+)', l.split('| paces')[0])}; p = {k: [float(a), float(b), float(c)] for k, a, b, c in re.findall(r'([A-Z]) (\d\.\d+)/(\d\.\d+)/(\d\.\d+)', l.split('paces')[1])}
    D[(m[2], int(m[3]))] = {k: (one[k], min(p[k]) - one[k], p[k][1] - one[k]) for k in p if k in one}
for u in ages:
    g = [D[(b, u)] for b in bs if (b, u) in D]
    if g: print(f'u{u:<5d} ({len(g)})', '  '.join(f"{k} {sum(x[k][0] for x in g) / len(g):.2f} {sum(x[k][1] for x in g) / len(g):+.3f} (4/s {sum(x[k][2] for x in g) / len(g):+.3f})" for k in rooms))
