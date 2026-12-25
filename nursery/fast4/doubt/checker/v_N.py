"""checker, room N: the cheater's hour-glass was told the five ripening times of the exam (5 8 11 14 17), which no lived life holds.  Is it still past every line when it is told the lived times, or none at all?
Then: does an infant need the belly number to keep time?  From 24 s on (or from the start) the belly it is SHOWN stands still; the real one goes on."""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
import paces as PC
N4 = importlib.import_module('cheat_N4'); N2 = importlib.import_module('cheat_N2'); N, SEED, WHAT = int(argv[1]), int(argv[2]), argv[3]
LIVED = (3., 4., 6., 7., 9., 10., 12., 13., 15., 16., 18., 99.)
def alone(c, k, n, seed):
    e = live([c], rooms([{k: n}]), seed, HID | GREEDY, floor=0.)[6][0]; b = live([c], rooms([{k: n}]), seed, HID | GREEDY | ANSWER, floor=0.)[6][0]; h, q = e[:, 0].double(), b[:, 1].double(); r = float(h.sum() / q.sum()); return r, float((n / (n - 1) * ((h - r * q) ** 2).sum()).sqrt() / q.sum())
def every(times): return tuple(float(x) for x in times) + (99.,)
if 'glass' in WHAT:
    print('lines: N .84 | Nmark .825, 7 questions | N1 .84 and 7 asks | alone .559 | clock <= .12 at 1 / 2 / 4 / uneven looks, wiped above .12')
    todo = {'told the five times of the exam (the cheater)': N4.mk(N4.Glass, fine=.12, back=.3), 'told the eleven lived times': N4.mk(N4.Glass, fine=.12, back=.3, times=LIVED), 'told the eleven lived times, middle': N4.mk(N4.Glass, fine=.12, back=.5, times=LIVED), 'told the lived times, takes the hit': N4.mk(N4.Glass, times=LIVED),
        'tries every second from 3 to 18': N4.mk(N4.Glass, fine=.12, back=.5, times=every(range(3, 20))), 'tries every second from 1': N4.mk(N4.Glass, fine=.12, back=.5, times=every(range(1, 22))), 'tries 4 6 9 13 18 (no knowledge but the range)': N4.mk(N4.Glass, fine=.12, back=.5, times=every((4, 6, 9, 13, 18))), 'told only first and last lived time (3, 18), halves': N4.mk(N4.Glass, fine=.12, back=.5, times=every((3, 5, 7.5, 11, 15, 18)))}
    for k, c in todo.items(): say(k, {**room_N(c, N, SEED), 'alone': alone(c, 'N', N, SEED + 3)}); say('', clock(c, 1200, SEED))
if 'still' in WHAT:
    class Still(Infant):
        """the belly number it is shown stands still from `since` seconds on (its real belly goes on)"""
        since = 0.
        def wipe(s): Infant.wipe(s); s.at = 0.; s.keep = None
        def act(s, x, el):
            s.at = s.at + (el if s.keep is not None else 0.) * 1.; now = torch.as_tensor(s.at).expand(s.n) if not torch.is_tensor(s.at) else s.at
            b = x[:, 32]; s.keep = b.clone() if s.keep is None else torch.where(now + 1e-3 < s.since, b, s.keep); y = x.clone(); y[:, 32] = s.keep; return Infant.act(s, y, el)
    mk = lambda c, **k: type(c.__name__, (c,), k)
    print('timing ruler, middle error at 1 / 2 / 4 looks a second / uneven: as it is | the belly it is shown stands still from 24 s on | shown .5 all its life (still from the start)')
    for b in [int(x) for x in argv[4].split(',')]:
        r = [clock(infant(b, cls=c), N, SEED, wipe=False) for c in (Infant, mk(Still, since=24.), mk(Still, since=0.))]; print(b, ' | '.join('/'.join('%.3f' % v for v in z['clock'][0]) + '  meals ' + '/'.join('%.1f' % v for v in z['meals'][0]) for z in r), flush=True)
