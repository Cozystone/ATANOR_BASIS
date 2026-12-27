"""What each part of the designer's is worth, eight judged births with it against eight without (the rule completed 12-25 12:3x, before any score): read on rooms.txt of the last exam (u8000, sheet 5522).
A part is KEPT only if the eight without it are, in some room, more than .03 behind AND more than two chance errors of the difference (births as the unit), or if in some line of the second tier more than three fewer of them pass.   PYTHONUTF8=1 python fast4/parts.py DIR"""
import sys, re, json; from pathlib import Path; sys.path.insert(0, 'fast4'); D = Path(sys.argv[1]); T = (D / 'rooms.txt').read_text(encoding='utf-8', errors='replace').splitlines()
B = dict(x.split(':') for x in re.search(r'births (.*)', T[0])[1].split()); V = {}
for x in T:
    if (m := re.match(r'\S+_(\d+)_u\d+ \|', x)): V.setdefault(m[1], {}).update({k: float(v) for k, v, _ in re.findall(r'\| ([A-Z]) ([\d.]+)/([\d.]+)', x)})
from verdict import read; Z = read(D); mean = lambda v: sum(v) / len(v); var = lambda v: sum((x - mean(v)) ** 2 for x in v) / (len(v) - 1)
for bit, name in ((8, "an untried act's place is unknown"), (1024, 'rest is an episode too'), (262144, 'all or none')):
    y, n = [b for b in B if int(B[b]) & bit], [b for b in B if not int(B[b]) & bit]; out, keep = [], []
    for k in 'ADGHKNPR':
        a, c = [V[b][k] for b in y], [V[b][k] for b in n]; d = mean(c) - mean(a); s = (var(a) / len(a) + var(c) / len(c)) ** .5; out.append(f'{k} {d:+.3f} ({s:.3f})'); keep += [f'room {k}'] if d < -.03 and d < -2 * s else []
    t = {k: (sum(Z[b][k][1] for b in y), sum(Z[b][k][1] for b in n)) for k in next(iter(Z.values())) if k[0] == '4'}; keep += [f'line {k}' for k, (p, q) in t.items() if p - q > 3]
    print(f'{bit} {name}: with {len(y)}, without {len(n)} | without minus with (chance error): ' + ' '.join(out)); print('     second tier, passing with / without: ' + ' '.join(f'{k[2:]} {p}/{q}' for k, (p, q) in t.items())); print('     ->', 'KEPT for ' + ', '.join(keep) if keep else 'dropped from the next brain')
