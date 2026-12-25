# a look's rows in short: rights at one look a second, and the worst pace against it, grouped by what differs.   python tmp/look.py RUN U key,key
import sys, re, ast
run, u, keys = sys.argv[1], sys.argv[2], sys.argv[3].split(','); born, rows = {}, {}
for x in open(f'trial/{run}.out', encoding='utf-8', errors='replace'):
    m = re.match(r'\s+birth (\S+) (\d+) (\S+) (\{.*\})', x)
    if m: born[m[2]] = ast.literal_eval(m[4]); continue
    m = re.match(r'\d\d:\d\d \S+_(\d+) (\d+) ', x)
    if m and m[2] == u:
        r = {k: float(v) for k, v in re.findall(r'\| ([A-Z]) ([\d.]+) [+-]', x)}; p = {k: [float(y) for y in v.split('/')] for k, v in re.findall(r'([A-Z]) ([\d.]+/[\d.]+/[\d.]+)X?', x.split('paces')[1])} if 'paces' in x else {}; rows[m[1]] = (r, p)
R = 'ADGHKNPR'; g = {}
for b, (r, p) in rows.items(): g.setdefault(tuple(born[b][k] for k in keys), []).append((r, p))
print(run, u, '| rooms at one look a second; below: at 2, 4 a second and uneven less that')
for k, v in sorted(g.items()):
    print(' '.join(f'{a}={b}' for a, b in zip(keys, k)), len(v), '|', ' '.join(f'{q} {sum(r[q] for r, _ in v) / len(v):.3f}' for q in R))
    if v[0][1]:
        for j, n in enumerate(('2/s', '4/s', 'uneven')): print('      ' + n.ljust(7), ' ' * 8, ' '.join(f'{q} {sum(p[q][j] - r[q] for r, p in v) / len(v):+.3f}' for q in R))
