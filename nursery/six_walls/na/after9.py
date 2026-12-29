# seat na, 12-30: rooms of childhood one by one after a little more living, old trust and new, many lives on the card.    python after9.py N TAG BRAIN BRAIN
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, engine as E, anyroom as Y, roomLot as RL, infant2 as I; N, TAG, FILES = int(ARG[0]), ARG[1], ARG[2:]; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); CHILD = 'yIL892ADGHKNPRJm'; OFF, ON = 1901858568, gift.OP; f = lambda x: ' '.join('%.2f' % float(v) for v in x); UN = [k for k in I.WORLDS if k not in CHILD + '~' and ord(k) < 0x2000]
ROOMS = os.environ.get('ROOMS', CHILD); A = {'old before': (FILES, OFF, None), 'new before': (FILES, ON, .3), 'old after': ([f'../na_check/{TAG}_old_{m}.pt' for m in range(len(FILES))], OFF, None), 'new after': ([f'../na_check/{TAG}_new_{m}.pt' for m in range(len(FILES))], ON, None)}; P = {}
for nm, (fs, op, sh) in A.items():
    P[nm] = (E.named(E.load(fs)), op)
    if sh: P[nm][0]['bank.trust'][:, 0] = math.log(sh)
print(time.strftime('%H:%M:%S'), 'lives', 2 * N, 'a room; brains', FILES, flush=True); T_ = {nm: [] for nm in P}
for k in ROOMS:
    o = []
    for nm, (p, op) in P.items():
        with torch.no_grad(): r = sum(Y.lives(p, [(k, N)], op, sh, True, floors=(.2,))[k][0].cpu() for sh in (881, 882)) / 2
        T_[nm].append(r); o.append(f'{nm} {f(r)}')
    print('  ', k, ' | '.join(o), time.strftime('%H:%M:%S'), flush=True)
print('   MEAN', ' | '.join(f'{nm} {f(torch.stack(r).mean(0))}' for nm, r in T_.items()))
