"""Does living on heal what an uncut life loses at every doorway?  (12-30 05:15, seat na)  Brains that have lived a day or two uncut with changing links (night/live), against the brain at birth, all without the board (old listening) or all with it: rooms of childhood lived one after another, had to take one.
   GIFTDIR=pair_live PAIRS=1 SHEETS=16 CPU=1 python uncut_days.py STRANDS VISITS DICE old|gift BIRTH d.pt[:copies] ..       (from nursery)"""
import sys, os; A_ = sys.argv[1:]; S_, V_, D_, HOWH, BIRTH = A_[:5]; MORE = A_[5:]; sys.argv = ['x', S_, V_, D_, 'child', BIRTH]; SRC = open('../na_check/door2.py', encoding='utf-8').read().split('# 1. the numbers')[0]
SRC = SRC.replace("st = (*st[:5], s5, *st[6:])", "st = (torch.where(CORE, blank[0], st[0]), *st[1:5], s5, *st[6:])"); assert 'CORE' in SRC; exec(compile(SRC, 'door2', 'exec')); OP = gift.OP if HOWH == 'gift' else 1901858568
birth = J.load([BIRTH]); ps, names = [{k: v[0] for k, v in birth.items()}], ['birth']
for f in MORE:
    f, _, c = f.partition(':'); z = torch.load(f, map_location='cpu'); arms = torch.load(os.path.dirname(f) + '/now.pt', map_location='cpu', weights_only=False)['arms']
    for m in ([int(x) for x in c.split(',')] if c else range(len(z))): ps.append({k: (z[m][k].reshape(birth[k][0].shape).float() if k in z[m] else birth[k][0]) for k in birth}); names.append(os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f)[:-3] + ' ' + arms[m])
B = len(ps); p = {k: torch.stack([q[k] for q in ps for _ in range(2)]).to(DEV) for k in birth}; CORE = torch.tensor([c for _ in ps for c in (False, True)], device=DEV)[:, None, None]; f = lambda x: '%.2f' % float(x); say('brains', B, 'missing links taken from birth:', [k for k in birth if MORE and k not in z[0]][:6])
for G, rooms in (('childhood', list(CHILD)), ('never lived, k p r w', list('kprw'))):
    mu, ha = live(p, [False] * (2 * B), rooms, DICE, VIS); say('uncut,', G)
    for b, n in enumerate(names):
        for c, t in enumerate(('goes on', 'core blank at the door')): c_ = lambda x, i, j, v: f(x[v, i:j, 2 * b + c].mean()); print(f'  {n:34s} {t:22s} first visit last half {c_(mu, 32, 64, 0)} | later visits 4-8 {c_(mu, 4, 8, slice(1, None))} 8-16 {c_(mu, 8, 16, slice(1, None))} 16-32 {c_(mu, 16, 32, slice(1, None))} last half {c_(mu, 32, 64, slice(1, None))} | by the hand {c_(ha, 32, 64, 0)} -> {c_(ha, 32, 64, slice(1, None))}', flush=True)
say('END %.0f s' % (time.time() - t0))
