import json, glob, re, os
FL = dict(A=.61, G=.5, K=.52, N=.69, P=.34, R=.52)
rows = []
for f in glob.glob('out/inf*.json'):
    m = re.match(r'inf(.*)_([A-Za-z]+)_(\d+)\.json', os.path.basename(f))
    if not m: continue
    tag, kinds, seed = m.groups()
    if not set('ADGHKNPR') <= set(kinds): continue
    H = json.load(open(f))
    def gap(e, k):
        if k == 'H': return e['hidden']['H'] - max(e['hidden_silent']['H'], e['hidden_swapped']['H'])
        return e['hidden_fed'][k] - max(e['hidden_fed_wiped'][k], FL.get(k, 0))
    try:
        L = [{k: gap(e, k) for k in 'ADGHKNPR' if k in e['hidden_fed']} for e in H]
    except Exception as x:
        continue
    if not L: continue
    n = [sum(v >= .15 for v in g.values()) for g in L]
    rows.append((max(n), tag, kinds, seed, H[-1]['u'], len(L), L[-1], H[-1], n))
rows.sort(key=lambda r: (-r[0], r[1]))
print(len(rows))
for r in rows:
    print(f"best {r[0]}/8 last {r[8][-1]}/8 {r[1]:22s} {r[2]:10s} {r[3]} u{r[4]:<5d} ex {r[5]:3d} | " + ' '.join(f"{k}{r[6].get(k, 0):.2f}" for k in 'ADGHKNPR') + ' | ' + ' '.join(f"{k}{r[7]['hidden_fed'].get(k, 0):.2f}" for k in 'ADGHKNPR'))
