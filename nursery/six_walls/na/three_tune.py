"""What makes the voices of three slow inside the brain?  (12-30 06:50, seat na)  python three_tune.py LIVES LOOKS DICE SEEDS    ways: how loudly a patch writes, how long it keeps, how sharply voices are told apart by how well they foretold"""
import sys, math, numpy as np; A_ = sys.argv[1:]; sys.argv = ['x', *A_[:4], 'ten', 'SP']; import three_np as T, port3 as Q3, time
W = {'as it is': {}, 'writes louder (2)': dict(p0=2.), 'keeps longer (5)': dict(p1=5.), 'louder and longer': dict(p0=2., p1=5.), 'trust .6': dict(s=.6), 'trust 1': dict(s=1.), 'trust 1, longer': dict(s=1., p1=5.), 'softer (-.5), longer': dict(p0=-.5, p1=5.)}; w_ = A_[4] if len(A_) > 4 else 't64'; only = A_[5].split(',') if len(A_) > 5 else None
for nm, d in W.items():
    if only and str(list(W).index(nm)) not in only: continue
    row = []
    for r in ('SPN', 'CAN', 'SP', 'CL'.replace('L', 'A')):
        m = 0.
        for s in T.SEEDS:
            port = Q3.brain(s, Q3.TEN + ' ' + ' '.join(f'{x}~{w_[1:]}' for x in Q3.THREES)); P = port['P']
            if 'p0' in d: P['pair.pace'][0] = d['p0']
            if 'p1' in d: P['pair.pace'][1] = d['p1']
            if 's' in d: t = P['bank.trust'].copy(); t[0] = math.log(d['s']); P['bank.trust'] = t
            m = m + T.live(port, r, T.DICE + sum(map(ord, r)))[0] / len(T.SEEDS)
        row.append(f'{r} ' + ' '.join('%.2f' % m[a:b].mean() for a, b in ((8, 16), (16, 32), (32, 64), (64, 128)) if b <= T.LK))
    print(f'{w_} {nm:22s}', ' | '.join(row), flush=True)
