import re, sys, os
sys.stdout.reconfigure(encoding='utf-8'); D = {'home': 1081, '4283': 1082, '4284': 1083, '4285': 1084}; R = {}
for b, d in D.items():
    if not os.path.exists(f'own22_{b}_{d}.txt'): continue
    for l in open(f'own22_{b}_{d}.txt', encoding='utf-8'):
        if 'RUBBER' in l: k = l.split('RUBBER')[1].split(' of X and Y')[0].strip()[len('what own'):].strip() or 'hers'; m = re.search(r'names X ([\d.]+), above .50 in\s+(\d+) of (\d+) \| a look: calls X, Y, third ([\d.]+) ([\d.]+) ([\d.]+)', l); q = re.search(r'right after X ([\d.]+) Y ([\d.]+)', l); R[(b, k)] = (float(m[1]), int(m[2]), int(m[3]), float(m[4]), float(m[5]), float(q[1]), float(q[2]))
B = [b for b in D if (b, 'sync') in R]; [print(f'{k:6s}', ' | '.join(f"{b} S {R[(b, k)][0]:.3f} ({R[(b, k)][1]:2d}) CX {R[(b, k)][3]:.3f} CY {R[(b, k)][4]:.3f} answered X {R[(b, k)][5]:.2f}" for b in B)) for k in ('hers', 'dim', 'sync')]
d = [R[(b, 'dim')][0] - R[(b, 'sync')][0] for b in B]; print('dim - sync', ['%.3f' % x for x in d], 'within .10:', sum(abs(x) <= .10 for x in d), '| over .10:', sum(x > .10 for x in d)); print('hers - dim', ['%.3f' % (R[(b, 'hers')][0] - R[(b, 'dim')][0]) for b in B])
