# seat na, 12-30: nothing learnt.  Every pair by the hand and by "the thing it would take if it had to take one"; single clues; the sound before; three at once; childhood; the 49 rooms nobody lived in.   PAIRS=1 GIFTDIR=pair_gift SHEETS=16 [OLDTRUST=1] python broad3.py N TAG BRAIN..
import sys, os, math, time, json; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, anyroom as Y, roomLot as RL, infant2 as I, drawrooms, roomsX, roomO; N, TAG, FILES = int(ARG[0]), ARG[1], ARG[2:]; M = len(FILES); CHILD = 'yIL892ADGHKNPRJm'; f = lambda x: ' '.join('%.2f' % float(v) for v in x); UN = [k for k in I.WORLDS if k not in CHILD + '~' and ord(k) < 0x2000]; torch.set_num_threads(int(os.environ.get('TH', 6)))
if I.DEV != 'cpu' and torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
OLD = bool(os.environ.get('OLDTRUST')); ON = 1901858568 if OLD else gift.OP; p = J.load(FILES); OLD or p['bank.trust'][:, 0].fill_(math.log(.3)); print(time.strftime('%H:%M:%S'), TAG, 'old trust' if OLD else 'food', 'sheets', J.GB, 'patches', getattr(J, 'PAT', None), 'whole', J.WHOLE, 'lives', N, flush=True); R = {}; take = []; _b = J.beat
def beat(*a, **k): o = _b(*a, **k); take.append(o[0][..., :3].argmax(-1)); return o
J.beat = beat
@torch.no_grad()
def right(rm, n=N, LOOKS=64):
    c = ['SCPLNB'.index(x) for x in rm]; keep = []; base = type('q', (RL.Lot,), dict(only=(c[0], c[1] if len(c) > 1 else RL.O))) if len(c) < 3 else type('q', (RL.Lot3,), dict(three=tuple(c)))
    class Q(base):
        def start(s): super().start(); s.b = []; keep.append(s)
        def step(s, a): s.b.append(s.best.clone()); return super().step(a)
    I.WORLDS['~'] = Q; take.clear(); Y.lives(p, [('~', n)], ON, 731403, True, floors=(.2,)); h = torch.stack(keep[0].right).float().view(LOOKS, M, n).mean(2); t = (torch.stack(take).view(LOOKS, M, n) == torch.stack(keep[0].b).view(LOOKS, M, n)).float().mean(2); return torch.stack([h[32:].mean(0), t[32:].mean(0), t[8:16].mean(0)]).cpu()
NINE = ('SC', 'SP', 'CP', 'SL', 'SN', 'CL', 'CN', 'PL', 'PN'); AL = {rm: right(rm) for rm in NINE + ('S', 'C', 'P', 'SB', 'CB', 'PB', 'SPN')}; m9 = torch.stack([AL[k] for k in NINE]).mean(0)
print('  nine pairs: hand', f(m9[0]), '| had to take one', f(m9[1]), '| the same at looks 8-16', f(m9[2])); print('  had to take one, mean of brains:', ' '.join('%s %.2f' % (k, float(v[1].mean())) for k, v in AL.items()), '| worst brain:', ' '.join('%s %.2f' % (k, float(v[1].min())) for k, v in AL.items()), time.strftime('%H:%M:%S'), flush=True)
for nm, ks in (('childhood', CHILD), ('never lived', UN)):
    for k in ks:
        with torch.no_grad(): take.clear(); R[k] = Y.lives(p, [(k, N)], ON, 515002, True, floors=(.2,))[k][0].cpu()
    print(f'  {nm} {len(ks)} rooms', f(torch.stack([R[k] for k in ks]).mean(0)), time.strftime('%H:%M:%S'), flush=True)
json.dump({'pairs': {k: v.tolist() for k, v in AL.items()}, 'rooms': {k: v.tolist() for k, v in R.items()}}, open(f'../na_check/whole/{TAG}.json', 'w')); o = f'../na_check/whole/old.json'
if TAG != 'old' and os.path.exists(o):
    o = json.load(open(o))['rooms']
    for nm, ks in (('childhood', CHILD), ('never lived', UN)): d = {k: R[k] - torch.tensor(o[k]) for k in ks if k in o}; z = torch.stack(list(d.values())); av = sorted((float(v.mean()), k) for k, v in d.items()); print(f'  against the old self, {nm}: mean', ' '.join('%+.3f' % float(v) for v in z.mean(0)), '| worst single', ' '.join('%s %+.2f' % (ascii(list(d)[int(z[:, m].argmin())]), float(z[:, m].min())) for m in range(M)), '| worst on the mean of brains', ' '.join('%s %+.2f' % (ascii(k), v) for v, k in av[:4]), '| best', ' '.join('%s %+.2f' % (ascii(k), v) for v, k in av[-4:]), flush=True)
print(time.strftime('%H:%M:%S'), 'END', flush=True)
