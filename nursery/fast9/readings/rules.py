"""the rules written in fast9/runs/g9.txt and g10.txt before any score, applied by program.   python tmp/rules.py [AGE=600]"""
import re, sys
U = int(sys.argv[1]) if len(sys.argv) > 1 else 600; R8 = 'ADGHKNPR'; B = (4283, 4284, 4285, 4286)
def read(f, tag):
    out = {}
    for l in open(f, encoding='utf-8', errors='replace'):
        m = re.match(r'\d\d:\d\d (\w+?)_ADGHKNPR_(\d+) (\d+) [\d.]+M \| (.*)', l)
        if not m or m[1] != tag or int(m[3]) != U or int(m[2]) not in B: continue
        a, p = m[4].split('| paces 2/s 4/s uneven'); one = {k: float(v) for k, v in re.findall(r'\b([A-Z]) ([\d.]+) [+-]', a)}
        pace = {k: [float(y) for y in v.rstrip('X').split('/')] for k, v in re.findall(r'\b([A-Z]) ([\d./]+X?)', p.split('|')[0])}; out[int(m[2])] = (one, pace)
    assert sorted(out) == list(B), (f, tag, sorted(out)); return out
mean = lambda x: sum(x) / len(x)
one = lambda D, k: [D[b][0][k] for b in B]
loss = lambda D, k: [D[b][0][k] - min(D[b][1][k]) for b in B]
def show(nm, D): print(f'{nm:4s}', ' '.join(f'{k} {mean(one(D, k)):.3f}' for k in R8), '| mean of eight', f'{mean([mean(one(D, k)) for k in R8]):.4f}', '| loss at the worst pace', ' '.join(f'{k} {mean(loss(D, k)):+.3f}' for k in 'ADGHKPR'))
E = 1e-9
old = read('trial/tlook13.out', sys.argv[2] if len(sys.argv) > 2 else 'tp') if U == 600 else None
g = {t: read('trial/g9.out', t) for t in ('na', 'nb', 'nc')}
if old: show('old', old)
for t in g: show(t, g[t])
na, nb, nc = g['na'], g['nb'], g['nc']
if old:
    dA = [x - y for x, y in zip(one(na, 'A'), one(old, 'A'))]; print('rule 1: A over the old memory', ' '.join(f'{x:+.2f}' for x in dA), f'mean {mean(dA):+.3f}', 'ok' if mean(dA) >= .02 - E and sum(x > 0 for x in dA) >= 3 else 'NOT')
    for k in 'DGHKPR': d = mean(one(na, k)) - mean(one(old, k)); print(f'        {k} {d:+.3f}', 'ok' if d >= -.03 - E else 'NOT')
print(f'        N {mean(one(na, "N")):.3f}', 'ok' if mean(one(na, 'N')) >= .90 - E else 'NOT', '|', ' '.join(f'{k} worst pace {-mean(loss(na, k)):+.3f} ' + ('ok' if mean(loss(na, k)) <= .05 + E else 'NOT') for k in 'ADGHKPR'))
l_, m_ = mean(loss(nb, 'A')) - mean(loss(na, 'A')), mean([mean(one(na, k)) for k in R8]) - mean([mean(one(nb, k)) for k in R8]); print(f'rule 2: without taste A loses {l_:+.3f} more at the worst pace (needs .015), mean of eight rooms {m_:+.3f} lower (needs .010):', 'taste STAYS' if l_ >= .015 - E or m_ >= .010 - E else 'taste is LEFT OUT')
d = [x - y for x, y in zip(loss(na, 'A'), loss(nc, 'A'))]; f = {k: mean(one(nc, k)) - mean(one(na, k)) for k in R8}; print(f'rule 3: the ear for the scene lessens A\'s loss by', ' '.join(f'{x:+.3f}' for x in d), f'mean {mean(d):+.3f}, rooms', ' '.join(f'{k} {v:+.3f}' for k, v in f.items()), ':', 'enters' if mean(d) >= .015 - E and sum(x > 0 for x in d) >= 3 and min(f.values()) >= -.03 - E else 'does NOT enter')
try: s = {t: read('trial/g10.out', t) for t in ('s1', 's2', 's3')}
except (AssertionError, FileNotFoundError): sys.exit()
for t in s: show(t, s[t])
for t, r in (('s1', 'A'), ('s2', 'B'), ('s3', 'C')):
    f = {k: mean(one(s[t], k)) - mean(one(na, k)) for k in R8}; print(f'rule {r}: {t} against na', ' '.join(f'{k} {v:+.3f}' for k, v in f.items()), 'no room lower by more than .03' if min(f.values()) >= -.03 - E else 'A ROOM FALLS', end=' ')
    if t == 's2': w = {k: mean(loss(s[t], k)) for k in 'ADGHKPR'}; print('| loss at the worst pace', ' '.join(f'{k} {v:.3f}' for k, v in w.items()), 'ok' if max(w.values()) <= .05 + E else 'NOT')
    elif t == 's3': w = {k: mean(loss(s[t], k)) - mean(loss(na, k)) for k in 'ADGHKPR'}; print('| more loss than na', ' '.join(f'{k} {v:+.3f}' for k, v in w.items()), 'ok: the record law is LEFT OUT' if max(w.values()) <= .015 + E and min(f.values()) >= -.03 - E else 'the record law stays')
    else: print('| and F by tmp/handF.py (2000 lives, sheet 81): higher by .05 and in three of four')
