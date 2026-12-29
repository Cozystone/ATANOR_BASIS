"""the home lines of a run, part by part: python table_of.py TAG [word,word]"""
import re, sys, torch; d = 'WORK/life_home/'; T = sys.argv[1]; want = (sys.argv[2:3] or ['rest,harm,belly,first'])[0].split(','); arms = None
try: arms = torch.load(f'{d}{T}/now.pt', map_location='cpu', weights_only=False)['arms']
except Exception: pass
L = open(f'{d}{T}.txt', encoding='utf-8').read().splitlines(); G = {}
for l in L:
    p, *q = [x.strip() for x in l.split('|')]
    for x in q:
        m = re.match(r'(.*?) ((?:-?\d+\.\d+ ?)+)(\(of.*)?$', x)
        if m: G.setdefault(m[1], []).append([float(v) for v in m[2].split()])
for k, name in (('rest', 'rest'), ('harm', 'on what harms'), ('belly', 'belly'), ('first', 'when food has run out, first other thing is the food'), ('food', 'on what feeds'), ('restfull', 'rests when a meal would run over'), ('restlow', 'rests when below half'), ('low', 'share of looks below half'), ('know', 'made to point it points at the food')):
    if k in want and name in G:
        print(name + ', parts 1 to', len(G[name]))
        for m in range(len(G[name][0])): print(f"   {arms[m] if arms else m!s:28s} " + ' '.join('%.3f' % r[m] if k == 'belly' else '%.2f' % r[m] for r in G[name]))
