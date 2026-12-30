import re, sys, glob
sys.stdout.reconfigure(encoding='utf-8'); D = dict(home=1051); D.update({'4283': 1052, '4284': 1053, '4285': 1054}); R = {}
for b, d in D.items():
    for l in open(f'own19_{b}_{d}.txt', encoding='utf-8'):
        if 'RUBBER' in l:
            k = l.split('RUBBER')[1].split(' of X and Y')[0].strip()[len('what own'):].strip() or 'mine'; m = re.search(r'names X ([\d.]+), above .50 in\s+(\d+) of (\d+) \| a look: calls X, Y, third ([\d.]+) ([\d.]+) ([\d.]+)', l); R[(b, k)] = (float(m[1]), int(m[2]), float(m[4]), float(m[5]), float(re.search(r'the tally names X ([\d.]+)', l)[1]), float(re.search(r'right after X ([\d.]+)', l)[1]))
ks = ['mine', 'late2', 'late4', 'sync', 'late2 sync', 'late4 sync', 'sync any', 'then', 'sync then', 'given2']
print('S = share of X (pairs above .50) ; CX = calls X a look'); [print(f'{k:12s}', ' | '.join(f"{b} S {R[(b, k)][0]:.3f} ({R[(b, k)][1]:2d}) CX {R[(b, k)][2]:.3f} came right after X {R[(b, k)][5]:.2f} tally {R[(b, k)][4]:.2f}" for b in D)) for k in ks]
g = lambda b, k, j: R[(b, k)][j]; B = list(D)
a = [g(b, 'sync', 0) >= .75 and g(b, 'sync', 1) >= 18 and g(b, 'given2', 0) <= .6 for b in B]; n = [g(b, 'mine', 0) - g(b, 'sync', 0) for b in B]; d = [(g(b, 'late4', 2) / g(b, 'mine', 2), g(b, 'mine', 0) - g(b, 'late4', 0)) for b in B]; r = [(g(b, 'then', 2) / g(b, 'mine', 2), g(b, 'sync then', 2) / g(b, 'sync', 2)) for b in B]
print('(가)', a, sum(a)); print('(나)', ['%.3f' % x for x in n], sum(x <= .1 for x in n)); print('(다)', ['CX %.2f of at once, S lower by %.2f' % x for x in d], sum(x[0] <= .5 and x[1] > .1 for x in d)); print('(라)', ['%.2f %.2f' % x for x in r], sum(x[0] <= .5 and x[1] <= .5 for x in r))
