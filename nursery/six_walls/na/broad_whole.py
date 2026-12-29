# seat na, 12-30: nothing learnt, the gift FOOD on, SHEETS as the environment says: childhood, the rooms nobody lived in, nine pairs, three clues at once.   SHEETS=64 BORN=7 python broad.py N BRAIN..      (card)
import sys, os, math, time, json; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, engine as E, anyroom as Y, roomLot as RL, infant2 as I; N, FILES = int(ARG[0]), ARG[1:]; M = len(FILES); torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); CHILD = 'yIL892ADGHKNPRJm'; f = lambda x: ' '.join('%.2f' % float(v) for v in x); UN = [k for k in I.WORLDS if k not in CHILD + '~' and ord(k) < 0x2000]
OLD = bool(os.environ.get('OLDTRUST')); ON = 1901858568 if OLD else gift.OP; p = E.named(E.load(FILES)); OLD or p['bank.trust'][:, 0].fill_(math.log(float(os.environ.get('SHARP', .3)))); tag = f"{'old trust' if OLD else 'food'} sheets {J.GB} dice {os.environ.get('BORN', 1)}"; print(time.strftime('%H:%M:%S'), tag, 'lives', N, flush=True); R = {}
@torch.no_grad()
def right(rm, LOOKS=64):
    c = ['SCPLNB'.index(x) for x in rm]; keep = []; base = type('q', (RL.Lot,), dict(only=tuple(c))) if len(c) < 3 else type('q', (RL.Lot3,), dict(three=tuple(c)))
    class Q(base):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], ON, 731403, True, floors=(.2,), T=LOOKS); return torch.stack(keep[0].right).float().view(LOOKS, M, N).mean(2)[LOOKS // 2:].mean(0).cpu()
A = {rm: right(rm) for rm in ('SC', 'SP', 'CP', 'SL', 'SN', 'CL', 'CN', 'PL', 'PN')}; print('  nine pairs', f(torch.stack(list(A.values())).mean(0)), '| place with thing', f((A['SP'] + A['CP']) / 2), '| shape x colour', f(A['SC']), '| three at once', f(right('SPN')), time.strftime('%H:%M:%S'), flush=True)
for nm, ks in (('childhood', CHILD), ('never lived', UN)):
    for k in ks:
        with torch.no_grad(): R[k] = Y.lives(p, [(k, N)], ON, 515002, True, floors=(.2,))[k][0].cpu()
    print(f'  {nm} {len(ks)} rooms', f(torch.stack([R[k] for k in ks]).mean(0)), time.strftime('%H:%M:%S'), flush=True)
json.dump({'pairs': {k: v.tolist() for k, v in A.items()}, 'rooms': {k: v.tolist() for k, v in R.items()}}, open(f"../na_check/whole/broad_{'old' if OLD else J.GB}_{os.environ.get('BORN', 1)}.json", 'w')); print(time.strftime('%H:%M:%S'), 'END', flush=True)
