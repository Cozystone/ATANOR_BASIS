"""table.py FILE RUN FORM,FORM,..  [KINDS]     (seat 기억, 12-30 09:10)  the sheets of two_counts.py ("had she to pick") or lived_on.py, averaged by form: the forms of a run stand in turn (copy 0 the first, copy 1 the second ..)"""
import re, sys; F, RUN, NAMES = sys.argv[1:4]; NAMES = NAMES.split(','); q = len(NAMES); T = open(F, encoding='utf-8').read()
def row(x, b): return ' '.join(f'{y:.3f}' for y in x) + f'  mean {sum(x) / len(x):.3f} ({sum(x) / len(x) - b:+.3f})'
if 'living on, rooms' in T:      # lived_on.py: the birth's column first
    kind = None
    for l in T.splitlines():
        m = re.match(r'(\S), (\d+) lives', l); kind = m.group(1) if m else kind
        if l.startswith('=='): print(l)
        for key, say in (('   empty mind', 'empty'), ('   living on, rooms', 'on'), ('   2nd room', '2nd'), ('   8th room', '8th')):
            if l.startswith(key):
                v = [float(x) for x in re.findall(r'\d\.\d{3}', l)]; print(f'{kind} {say:5s} birth {v[0]:.3f} | ' + ' | '.join(f'{n} {row(v[1 + i::q], v[0])}' for i, n in enumerate(NAMES)))
else:
    v = {}; K = sys.argv[4] if len(sys.argv) > 4 else None
    for l in T.splitlines():
        if ' copy ' in l: n, r = l.split(' copy ', 1); v[n.strip(), int(r.split()[0])] = {k: float(b) for k, a, b in re.findall(r'(\S) ([\d.]+)/([\d.]+)', r)}
    birth = next(y for (n, c), y in v.items() if n.startswith('snap')); K = K or ''.join(birth); print('birth', ' '.join(f'{k} {birth[k]:.2f}' for k in K), f'| mean {sum(birth[k] for k in K) / len(K):.3f}')
    for d in sorted({n for n, _ in v if n.startswith(RUN + '/')}, key=lambda n: int(n.split('/d')[1])):
        for i, nm in enumerate(NAMES):
            x = [y for (n, c), y in sorted(v.items(), key=lambda z: z[0][1]) if n == d and c % q == i]
            if not x: continue
            if len(K) <= 3: print(f'  {d:12s} {nm:12s} ' + ' | '.join(f'{k} {row([y[k] for y in x], birth[k])}' for k in K))
            else:
                m = [sum(y[k] for k in K) / len(K) - sum(birth[k] for k in K) / len(K) for y in x]; w = [min((y[k] - birth[k], k) for k in K) for y in x]; avg = sorted((sum(y[k] for y in x) / len(x) - birth[k], k) for k in K); print(f'  {d:12s} {nm:12s} mean of the rooms ' + ' '.join(f'{a:+.3f}' for a in m) + f'  ({sum(m) / len(m):+.3f}) | worst ' + ' '.join(f'{k}{a:+.2f}' for a, k in w) + ' | lowest on the mean ' + ' '.join(f'{k}{a:+.3f}' for a, k in avg[:4]) + ' | highest ' + ' '.join(f'{k}{a:+.3f}' for a, k in avg[-3:]))
