# seat na: rooms and pairs with the gift as the files have it (GIFTDIR, SHEETS, WHOLE, HEAD), on the processor.   python wholecpu.py N ROOMS PAIRS BRAIN..
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, anyroom as Y, roomLot as RL, infant2 as I; torch.set_num_threads(int(os.environ.get('TH', 6))); N, ROOMS, PAIRS, FILES = int(ARG[0]), ARG[1], ARG[2].split(','), ARG[3:]; M = len(FILES); f = lambda x: ' '.join('%.2f' % float(v) for v in x); p = J.load(FILES); ON = gift.OP
@torch.no_grad()
def right(rm):
    c = ['SCPLNB'.index(x) for x in rm]; keep = []; base = type('q', (RL.Lot,), dict(only=(c[0], c[1] if len(c) > 1 else RL.O))) if len(c) < 3 else type('q', (RL.Lot3,), dict(three=tuple(c)))
    class Q(base):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], ON, 731407, True, floors=(.2,)); return torch.stack(keep[0].right).float().view(64, M, N).mean(2)[32:].mean(0)
with torch.no_grad(): r = {k: Y.lives(p, [(k, N)], ON, 515002, True, floors=(.2,))[k][0] for k in ROOMS}
a = {k: right(k) for k in PAIRS}; print(time.strftime('%H:%M:%S'), f"sheets {J.GB} whole {J.WHOLE} head {getattr(J, 'HEAD', None)} |", ' '.join(f'{k}: {f(v)} |' for k, v in r.items()), 'MEAN', f(torch.stack(list(r.values())).mean(0)), '||', ' '.join(f'{k}: {f(v)} |' for k, v in a.items()), 'MEAN', f(torch.stack(list(a.values())).mean(0)), flush=True)
