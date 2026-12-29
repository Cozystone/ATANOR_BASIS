"""seat maker, 12-30, fifth part: a check of my own claim.  At a true call the named thing is one of the two that did not feed; whoever merely gets up at a call and goes to either is right half the time and knows no name.
So for the first, second and third call after the same visit: went to the NAMED thing / to the OTHER one / STAYED at the old food / rested.   A name is known only if named is well above other.
python maker/move5.py N LIFE"""
import sys, os; A_ = sys.argv[1:]; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]; sys.argv = ['x'] + A_[:2]
import move as Mv, torch, time; from move import Home, J, N, P, first, memory, DEV
from move3 import visit
z = torch.load(A_[1], map_location='cpu', weights_only=False); b = first(z); S = 'yIL892ADGHKNPRJm_4286'; print(time.strftime('%F %H:%M:%S'), 'copies', N, '| each call: named other stayed rested', flush=True)
def ask(body, mind, n=3):
    h = Home(body, [mind], 31); out = []
    for _ in range(8): h.look()
    for _ in range(n):
        f = h.food(); k = h.other(); h.feed(k); m = h.look(k); r = lambda q: q.float().mean().item(); out.append((r(m == k), r((m != k) & (m != f) & (m >= 0)), r(m == f), r(m < 0)))
        for _ in range(3): h.look()
    return ' | '.join('%.2f %.2f %.2f %.2f' % x for x in out)
print(f'{"home brain, saved memory, no visit":48s}', ask(b, ('old', memory(z, 'own'))), flush=True); print(f'{"home brain, nothing in memory":48s}', ask(b, ('old', memory(z, 'blank'))), flush=True)
for nm, f, Ts in (('home brain', f'one5_{S}_u300', (0, 290, 1490)), ('mended (sib1)', f'sib1_{S}_u24', (0, 290, 1490)), ('mix2', f'mix2_{S}_u268', (0, 290))):
    P[f] = J.load([f'out/snap/{f}.pt']); h = Home(b, [(f, memory(z, 'own'))], 78); visit(h); t = 0
    for T in Ts: h.alone(T - t); t = T; print(f'{nm + ", %d looks after the visit" % T:48s}', ask(h.body(), tuple(h.minds[0])), flush=True)
print(time.strftime('%H:%M:%S'))
