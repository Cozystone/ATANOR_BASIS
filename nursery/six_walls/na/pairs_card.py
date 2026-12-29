# seat na, 12-30: nine pairs, one clue, three clues on the card, nothing learnt.   SHEETS=128 FEET=23 BORN=31 python pairs_card.py N BRAIN..
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, engine as E, anyroom as Y, roomLot as RL, infant2 as I; N, FILES = int(ARG[0]), ARG[1:]; M = len(FILES); torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); f = lambda x: ' '.join('%.2f' % float(v) for v in x); p = E.named(E.load(FILES)); p['bank.trust'][:, 0].fill_(math.log(.3)); ON = gift.OP
@torch.no_grad()
def right(rm, LOOKS=64):
    c = ['SCPLNB'.index(x) for x in rm]; keep = []; base = type('q', (RL.Lot,), dict(only=(c[0], c[1] if len(c) > 1 else RL.O))) if len(c) < 3 else type('q', (RL.Lot3,), dict(three=tuple(c)))
    class Q(base):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], ON, 731409, True, floors=(.2,), T=LOOKS); return torch.stack(keep[0].right).float().view(LOOKS, M, N).mean(2)[LOOKS // 2:].mean(0).cpu()
A = {rm: right(rm) for rm in ('SC', 'SP', 'CP', 'SL', 'SN', 'CL', 'CN', 'PL', 'PN', 'S', 'SPN')}; nine = torch.stack([A[k] for k in list(A)[:9]]).mean(0)
print(time.strftime('%H:%M:%S'), f"sheets {J.GB} feet {os.environ.get('FEET', '23')} dice {os.environ.get('BORN', 1)} | nine pairs", f(nine), 'mean %.2f' % nine.mean(), '| by pair, mean of brains', ' '.join('%s %.2f' % (k, float(v.mean())) for k, v in A.items()), flush=True)
