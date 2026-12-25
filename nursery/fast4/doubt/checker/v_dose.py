"""checker, room N: is it the message or the dose?  Only the look at which a ripe bite was felt is touched; everything else is as judged.  x[50] = 10 x (what the belly's worth rose) / (length of the look); the gates of the infant get the true length of that look.
   as judged | bite felt whole, gates by the true length (the old rule) | bite felt whole and its look counted as one second (right dose, no message) | the same dose given as a look of .25 s (a false message)
   python v_dose.py N SEED BIRTHS"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
N, SEED, WHO = int(argv[1]), int(argv[2]), [int(x) for x in argv[3].split(',')]; o = torch.zeros(1, dtype=torch.int32); SEENBITES = [0, 0]
class Dosed(Infant):
    way = 'as'
    def act(s, x, el):
        if s.way == 'as': return super().act(x, el)
        x = x.clone(); whole = x[:, 50] * el; bite = whole > 1.; SEENBITES[0] += int(bite.sum()); SEENBITES[1] += len(bite)      # a bite lifts the worth of the belly by more than .1 (times ten); rest and unripe touches change it by at most .04
        look = {'old': None, 'one': 1., 'quick': .25}[s.way]; x[:, 50] = torch.where(bite, whole / (look or 1.), x[:, 50]); el = el if look is None else torch.where(bite, torch.full_like(el, look), el); return super().act(x, el)
def kind(w): return type('Dosed_' + w, (Dosed,), dict(way=w))
print('timing ruler of room N, middle error at 1 / 2 / 4 looks a second / uneven')
T = {}
for b in WHO:
    row = []
    for w in ('as', 'old', 'one', 'quick'): a = CK.clock([infant(b, kind(w))], o, N, SEED)[0, :, 0].tolist(); T.setdefault(w, []).append(a); row.append(w + ' ' + '/'.join('%.3f' % x for x in a))
    print(b, ' | '.join(row), flush=True)
for w, v in T.items(): t = torch.tensor(v); print(f'{w:6s} mean', '/'.join('%.3f' % x for x in t.mean(0).tolist()), 'se', '/'.join('%.3f' % x for x in (t.std(0) / len(t) ** .5).tolist()), '| within .12 at every pace:', int((t.amax(1) <= .12).sum()), 'of', len(t))
print('bites among the looks', SEENBITES[0] / max(1, SEENBITES[1]))
