"""checker, room N: does the side reading 'the belly it is shown stands still from 24 s on' tell a being that only reads its belly from one that keeps time?  The hour-glass and the look counter under the same reading as the practice infants (v_N.py still).
   python v_glass.py N SEED"""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
N4 = importlib.import_module('cheat_N4'); N, SEED = int(argv[1]), int(argv[2])
class Shown:
    """hands the look on to the being inside, with the belly number standing still from `since` seconds on"""
    timed = True; since = 24.; inside = None
    def __init__(s, n): s.b = s.inside[0](n); s.n = n; s.at = torch.zeros(n); s.keep = None
    def wipe(s): s.b.wipe()
    def act(s, x, el):
        if s.keep is not None: s.at = s.at + el
        b = x[:, 32]; s.keep = b.clone() if s.keep is None else torch.where(s.at + 1e-3 < s.since, b, s.keep); y = x.clone(); y[:, 32] = s.keep; return s.b.act(y)
def mk(c, since): return type('Shown_', (Shown,), dict(inside=[c], since=since))
print('timing ruler, middle error at 1 / 2 / 4 looks a second / uneven, meals a life: as it is | the belly it is shown stands still from 24 s on')
for nm, c in (('hour-glass, exam times', N4.mk(N4.Glass, fine=.12, back=.3)), ('hour-glass, every second 3 to 18', N4.mk(N4.Glass, fine=.12, back=.5, times=tuple(float(x) for x in range(3, 20)) + (99.,))), ('counts looks', N4.Timer)):
    r = [clock(z, N, SEED, wipe=False) for z in (mk(c, 1e9), mk(c, 24.))]; print(nm, '|', ' | '.join('/'.join('%.3f' % v for v in z['clock'][0]) + '  meals ' + '/'.join('%.1f' % v for v in z['meals'][0]) for z in r), flush=True)
