# seat na, 12-30: does the new trust (by food foretold) hurt or help anywhere else?  Every room there is, old trust and new side by side on copies.   python allrooms.py N SHEET SHARP BRAIN..
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; sys.path.insert(0, "../na_check")
import torch, infant2 as I, anymind as Y; KEYS = sorted(I.WORLDS)
torch.set_num_threads(6); N, SHEET, SHARP, FILES = int(ARG[0]), int(ARG[1]), float(ARG[2]), ARG[3:]; J, OP = Y.J, 1901858568; M = 2 * len(FILES); CHILD = 'yIL892ADGHKNPRJm'; f = lambda x: ' '.join('%+.2f' % float(v) for v in x)
p = J.load([x for x in FILES for _ in range(2)]); p['food'] = torch.tensor([[math.log(SHARP), 1. - (m % 2)] for m in range(M)]); R = {}
for a in range(0, len(KEYS), 8):
    ks = KEYS[a:a + 8]
    for k in ks:
        try:
            with torch.no_grad(): R[k] = Y.lives(p, [(k, N)], OP, SHEET, True, floors=(.2,))[k][0]
        except Exception as e: print('room', k, 'left out:', repr(e)[:80])
D = torch.stack([R[k] for k in R]); ks = list(R); d = D[:, 1::2] - D[:, 0::2]; ch = torch.tensor([k in CHILD for k in ks])
print(time.strftime('%H:%M:%S'), 'lives', N, 'rooms', len(ks), 'sharp', SHARP); [print(nm, 'rooms', int(m.sum()), '| old', ' '.join('%.3f' % x for x in D[m][:, 0::2].mean(0)), '| new', ' '.join('%.3f' % x for x in D[m][:, 1::2].mean(0)), '| new - old', f(d[m].mean(0)), '| better in', (d[m] > .02).sum(0).tolist(), 'worse in', (d[m] < -.02).sum(0).tolist()) for nm, m in (('childhood', ch), ('never lived', ~ch))]
o = d.mean(1).argsort(); print('worst', ' '.join('%s %s' % (ks[i], f(d[i])) for i in o[:9])); print('best ', ' '.join('%s %s' % (ks[i], f(d[i])) for i in o.flip(0)[:12]))
