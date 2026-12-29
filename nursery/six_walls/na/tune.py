# seat na, 12-30: the cost of the new trust in rooms 9 (names) and I (whom to trust) against its gain on pairs: how sharp, how long it remembers.   FADE=.98 python tune.py N ROOMS SHARPS BRAIN..
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot as RL; torch.set_num_threads(int(os.environ.get('TH', 6)))
N, ROOMS, SH, FILES = int(ARG[0]), ARG[1], [float(x) for x in ARG[2].split(',')], ARG[3:]; OFF, ON = 1901858568, gift.OP; S_, B_ = len(SH), len(FILES); q = J.load(FILES); on = J.load([x for x in FILES for _ in SH]); on['bank.trust'][:, 0] = torch.tensor([math.log(s) for _ in FILES for s in SH]); f = lambda x: ' '.join('%.2f' % float(v) for v in x)
nm = [x.split('/')[-1].replace('_yIL892ADGHKNPRJm', '')[:9] for x in FILES]
@torch.no_grad()
def pairs(p, op, M):
    out = []
    for r in RL.PAIRS:
        keep = []
        class Q(type('q', (RL.Lot,), dict(only=r))):
            def start(s): super().start(); keep.append(s)
        I.WORLDS['~'] = Q; Y.lives(p, [('~', N // 2)], op, 883, True, floors=(.2,)); out.append(torch.stack(keep[0].right).float().view(64, M, N // 2).mean(2)[32:].mean(0))
    return torch.stack(out).mean(0)
fades = [float(x) for x in os.environ.get('FADE', '.98,.95,.9').split(',')]; print(time.strftime('%H:%M:%S'), 'lives', N, '| old trust, then sharpness', SH, flush=True); R0 = {k: Y.lives(q, [(k, N)], OFF, 881, True, floors=(.2,))[k][0] for k in ROOMS} if True else 0; P0 = pairs(q, OFF, B_)
for fa in fades:
    J.LAMB = fa; print('remembers', fa)
    for k in ROOMS:
        with torch.no_grad(): r = Y.lives(on, [(k, N)], ON, 881, True, floors=(.2,))[k][0].view(B_, S_)
        print('   room ', k, ' | '.join(f'{nm[b]} {float(R0[k][b]):.2f} -> {f(r[b])}' for b in range(B_)), flush=True)
    r = pairs(on, ON, B_ * S_).view(B_, S_); print('   nine pairs', ' | '.join(f'{nm[b]} {float(P0[b]):.2f} -> {f(r[b])}' for b in range(B_)), time.strftime('%H:%M:%S'), flush=True)
