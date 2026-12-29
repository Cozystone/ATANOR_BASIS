# seat na, 12-30: where does the new trust COST something?  Old and new trust on the same lives, two sheets of lives, every brain by itself.   python worst.py N ROOMS BRAIN..
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, anyroom as Y, infant2 as I; torch.set_num_threads(6)
N, ROOMS, FILES = int(ARG[0]), ARG[1], ARG[2:]; OFF, ON = 1901858568, gift.OP; q = J.load(FILES); on = {**q, 'bank.trust': q['bank.trust'].clone()}; on['bank.trust'][:, 0] = math.log(.3); M = len(FILES); out = {}
print(time.strftime('%H:%M:%S'), 'lives', N, 'a sheet; every number is new minus old, sheet one / sheet two', flush=True); print('room', ' '.join(f.split('/')[-1].replace('_yIL892ADGHKNPRJm', '')[:16].rjust(22) for f in FILES))
for k in ROOMS:
    r = []
    for sh in (881, 882):
        with torch.no_grad(): a, b = Y.lives(q, [(k, N)], OFF, sh, True, floors=(.2,))[k][0], Y.lives(on, [(k, N)], ON, sh, True, floors=(.2,))[k][0]
        r.append((a, b))
    print('  ', k, ' ', ' '.join('%.2f->%.2f (%+.2f %+.2f)' % ((r[0][0][m] + r[1][0][m]) / 2, (r[0][1][m] + r[1][1][m]) / 2, r[0][1][m] - r[0][0][m], r[1][1][m] - r[1][0][m]) for m in range(M)), flush=True)
print(time.strftime('%H:%M:%S'))
