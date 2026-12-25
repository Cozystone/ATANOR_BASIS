"""how far the three judges (plain_5 = slow, fast rooms = lines.py and paces.py and clockN.py, slow5 = other hand) lie apart on the sixteen PRACTICE infants, in units of their joint chance error.  Reads files only.
   standard errors: mine for a life of each room and infant (se_tp.json), slow5's own for its cells"""
import json, re, math, os
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/'; T = NUR + 'trial/hard4_tp_u600_7/'; HERE = NUR + 'tmp/g3doubt/clerk/'
se = json.load(open(HERE + 'se_tp.json')); S5 = json.load(open(NUR + 'tmp/g3sec/judge/hard4_tp_u600_7.json')); C = {k.split(':')[0]: v for k, v in S5['cells'].items()}; fast = {r['file']: r for r in json.load(open(T + 'lines.json'))}
plain = {}
for x in open(T + 'rooms.txt', encoding='utf-8'):
    m = re.match(r'(\S+_u\d+) \|', x)
    if m:
        for k, v, w in re.findall(r'\| ([A-Z]) ([\d.]+)/([\d.]+)', x): plain.setdefault(m[1], {})[k] = (float(v), float(w))
pace = {}
for x in open(T + 'paces.txt', encoding='utf-8'):
    m = re.match(r'(\S+_u\d+) \d+ ', x)
    if m:
        for k, v in re.findall(r'\| ([A-Z]) ([\d.X/]+)', x): pace.setdefault(m[1], {})[k] = [float(y.rstrip('X')) for y in v.split('/')]
clock = {}
for x in open(T + 'clock.txt', encoding='utf-8'):
    m = re.match(r'(\S+_u\d+) \d+ ([\d./]+) \| ([\d./]+)', x)
    if m: clock[m[1]] = [[float(y) for y in q.split('/')] for q in (m[2], m[3])]
life = lambda f, k: se[f][k]['se'] * se[f][k]['lives'] ** .5      # chance error of one life
n5 = S5['n']; print('infants', len(plain), len(fast), len(pace), len(clock), len(C), '| slow5 lives', n5)
def tell(name, z, d, per):
    n = len(z); rms = (sum(x * x for x in z) / n) ** .5; print(f'{name}: {n} comparisons, rms z {rms:.2f}, largest |z| {max(map(abs, z)):.2f}, over 2: {sum(abs(x) > 2 for x in z)}, over 3: {sum(abs(x) > 3 for x in z)}; largest gap {max(map(abs, d)):.4f}')
    for k, v in per.items(): m = sum(v) / len(v); s = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5 / len(v) ** .5; print(f'     {k}: mean gap {m:+.4f} +- {s:.4f}', end='')
    print()
LV = dict(G=2)
for nm, A_, nA, B_, nB in (('slow (plain_5) - fast (lines.py)', lambda f, k: plain[f][k][0], lambda k: 2000 * (2 if k == 'G' else 1), lambda f, k: fast[f][k][0], lambda k: 2000 * (3 if k == 'G' else 1)),
                           ('slow (plain_5) - slow5 at 1/s', lambda f, k: plain[f][k][0], lambda k: 2000 * (2 if k == 'G' else 1), lambda f, k: C[f][k + ' 1']['right'], lambda k: n5 * (4 if k == 'G' else 1)),
                           ('fast (lines.py) - slow5 at 1/s', lambda f, k: fast[f][k][0], lambda k: 2000 * (3 if k == 'G' else 1), lambda f, k: C[f][k + ' 1']['right'], lambda k: n5 * (4 if k == 'G' else 1))):
    z, d, per = [], [], {}
    for f in plain:
        for k in 'ADGHKNPR': g = A_(f, k) - B_(f, k); s = life(f, k) * (1 / nA(k) + 1 / nB(k)) ** .5; z.append(g / s); d.append(g); per.setdefault(k, []).append(g)
    tell(nm, z, d, per)
z, d, per = [], [], {}
for f in plain:
    for k in 'ADGHKNPR':
        for j, p in enumerate(('1', '0.5', '0.25', 'u')): c = C[f][f'{k} {p}']; g = pace[f][k][j] - c['right']; nf = 1000 * (6 if k == 'G' else 1); s = c['se'] * (1 + n5 * (4 if k == 'G' else 1) / nf) ** .5; z.append(g / s); d.append(g); per.setdefault(k + ' ' + p, []).append(g)
tell('fast paces (paces.py) - slow5, every pace', z, d, per)
z, d, per = [], [], {}
for f in plain:
    for j, p in enumerate(('1', '0.5', '0.25', 'u')): r = C[f]['N ' + p]['ruler']; g = clock[f][0][j] - r['middle']; s = max(r['se'], 1e-4) * (1 + n5 / 500) ** .5; z.append(g / s); d.append(g); per.setdefault(p, []).append(g)
tell('timing ruler, fast (clockN.py) - slow5', z, d, per)
print('ruler se of slow5 at', n5, 'lives:', ' '.join(f"{C[f]['N ' + p]['ruler']['se']:.4f}" for f in list(plain)[:6] for p in ('1', '0.5', '0.25', 'u')))
# wrong side of a line by another judge: which decisions of the practice infants would change with the judge
HELD = dict(A=.883, D=.754, G=.65, K=.75, N=.84, P=.6175, R=.841); ch = []
for f in plain:
    for k, L in HELD.items():
        v = [plain[f][k][0], fast[f][k][0], C[f][k + ' 1']['right']]; s = {x >= L for x in v}
        if len(s) > 1: ch.append((f.split('_')[-2], k, [round(x, 3) for x in v], L))
print('line 1: decisions on which the judges differ', len(ch), 'of', len(plain) * len(HELD), ch)
ch = []
for f in plain:
    for k in 'ADGHKPR':
        a = min(pace[f][k][1:]) - pace[f][k][0]; b = min(C[f][f'{k} {p}']['right'] for p in ('0.5', '0.25', 'u')) - C[f][k + ' 1']['right']
        if (a >= -.05) != (b >= -.05): ch.append((f.split('_')[-2], k, round(a, 3), round(b, 3)))
print('line 3: decisions on which the judges differ', len(ch), 'of', len(plain) * 7, ch)
