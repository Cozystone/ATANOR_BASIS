import re, sys, os
sys.stdout.reconfigure(encoding='utf-8'); D = {'home': 1061, '4283': 1062, '4284': 1063, '4285': 1064}; R = {}
for b, d in D.items():
    if not os.path.exists(f'own20_{b}_{d}.txt'): continue
    for l in open(f'own20_{b}_{d}.txt', encoding='utf-8'):
        if 'RUBBER' in l: k = l.split('RUBBER')[1].split(' of X and Y')[0].strip()[len('what own yown'):].strip() or 'both hers'; m = re.search(r'names X ([\d.]+), above .50 in\s+(\d+) of (\d+) \| a look: calls X, Y, third ([\d.]+) ([\d.]+) ([\d.]+)', l); R[(b, k)] = (float(m[1]), int(m[2]), int(m[3]), float(m[4]), float(m[5]))
B = [b for b in D if (b, 'given2') in R]; [print(f'{k:10s}', ' | '.join(f"{b} S {R[(b, k)][0]:.3f} ({R[(b, k)][1]:2d}) CX {R[(b, k)][3]:.3f} CY {R[(b, k)][4]:.3f}" for b in B)) for k in ('both hers', 'sync', 'sync then', 'then', 'given2')]
g = lambda b, k, j: R[(b, k)][j]; a = [(g(b, 'sync', 0) - g(b, 'sync then', 0), g(b, 'sync then', 2) - g(b, 'sync then', 1)) for b in B]; c = [g(b, 'sync then', 3) / g(b, 'sync', 3) for b in B]; e = [g(b, 'sync then', 4) / g(b, 'sync', 4) for b in B]
print('(가)', ['%.3f, below .50 in %d' % x for x in a], sum(x[0] >= .15 and x[1] >= 18 for x in a)); print('(나)', ['%.2f' % x for x in c], sum(x <= .5 for x in c)); print('(다)', ['%.2f' % x for x in e], sum(x >= .8 for x in e)); print('beside: hers that then comes by itself', ['%.3f' % (g(b, 'both hers', 0) - g(b, 'then', 0)) for b in B])
