"""The bell (12-25, before any score): how far the three judges lie apart on one exam age.  plain_5 decides lines 1 and 2, the fast rooms decide room N's two extra demands, line 3 and the second tier; slow5, written by another hand from SECONDS.md, only rings.
STOP and find out why, before any verdict, if for one pair of judges the rms of (difference / joint chance error) is over 1.4, or one cell differs by more than 4.5 joint errors, or the timing ruler by more than .03.
   PYTHONUTF8=1 python fast4/bell.py trial/hard4_TAG_uU_SHEET      chance errors: slow5's own for that infant, room and pace, scaled to the other judge's lives"""
import sys, re, json
from pathlib import Path
D = Path(sys.argv[1]); C = {k.split(':')[0]: v for k, v in json.load(open(f'tmp/g3sec/judge/{D.name}.json'))['cells'].items()}; T = lambda f: (D / f).read_text(encoding='utf-8', errors='replace').splitlines(); N = int(re.search(r'lives (\d+)', T('rooms.txt')[0])[1]); P = ('1', '0.5', '0.25', 'u')
plain = {}
for x in T('rooms.txt'):
    if (m := re.match(r'(\S+_u\d+) \|', x)): plain.setdefault(m[1], {}).update({k: float(v) for k, v, _ in re.findall(r'\| ([A-Z]) ([\d.]+)/([\d.]+)', x)})
fast = {r['file'].split('/')[-1].replace('.pt', ''): {k: r[k][0] for k in 'ADGHKNPR'} for r in json.load(open(D / 'lines.json'))}
pace = {m[1]: {k: [float(y.rstrip('X')) for y in v.split('/')] for k, v in re.findall(r'\| ([A-Z]) ([\d.X/]+)', x)} for x in T('paces.txt') if (m := re.match(r'(\S+_u\d+) \d+ ', x))}; clock = {m[1]: [float(y) for y in m[2].split('/')] for x in T('clock.txt') if (m := re.match(r'(\S+_u\d+) \d+ ([\d./]+) \| ', x))}
G = lambda n, f: lambda k: n * (f if k == 'G' else 1); one = lambda f, k, p='1': max(C[f][f'{k} {p}']['se'], 2e-4) * C[f][f'{k} {p}']['lives'] ** .5; own = lambda k, p='1': C[next(iter(plain))][f'{k} {p}']['lives']; bad = []
def tell(name, cells):      # cells: (infant, room, gap, joint error)
    z = [(g / s, f.split('_')[-2], k, g) for f, k, g, s in cells]; rms = (sum(q[0] ** 2 for q in z) / len(z)) ** .5; top = max(z, key=lambda q: abs(q[0])); ring = rms > 1.4 or abs(top[0]) > 4.5
    print(f'{name:44s} {len(z)} cells, rms z {rms:.2f}, farthest {top[0]:+.2f} ({top[1]} {top[2]} {top[3]:+.3f}){"   RINGS" if ring else ""}'); bad.append(ring)
R = 'ADGHKNPR'; S = lambda f, k: C[f][f'{k} 1']['right']
tell('plain_5 against the fast rooms', [(f, k, plain[f][k] - fast[f][k], one(f, k) * (1 / G(N, 2)(k) + 1 / G(N, 3)(k)) ** .5) for f in plain for k in R])
tell('plain_5 against slow5', [(f, k, plain[f][k] - S(f, k), one(f, k) * (1 / G(N, 2)(k) + 1 / own(k)) ** .5) for f in plain for k in R])
tell('the fast rooms against slow5', [(f, k, fast[f][k] - S(f, k), one(f, k) * (1 / G(N, 3)(k) + 1 / own(k)) ** .5) for f in plain for k in R])
tell('the fast rooms against slow5, every pace', [(f, f'{k} {p}', pace[f][k][j] - C[f][f'{k} {p}']['right'], one(f, k, p) * (1 / G(N // 2, 6)(k) + 1 / own(k, p)) ** .5) for f in plain for k in R for j, p in enumerate(P)])
r = [(abs(clock[f][j] - C[f][f'N {p}']['ruler']['middle']), f.split('_')[-2], p) for f in plain for j, p in enumerate(P)]; top = max(r); print(f'timing ruler{"":32s} {len(r)} cells, farthest {top[0]:.3f} ({top[1]}, {top[2]}){"   RINGS" if top[0] > .03 else ""}'); bad.append(top[0] > .03)
print('THE BELL RINGS: no verdict until it is known why' if any(bad) else 'the judges agree')
