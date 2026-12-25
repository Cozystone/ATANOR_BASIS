"""room N again: timers that work.  Elapsed 'k' since the last meal in the being's own unit: looks (Looks), or the fall of its belly (Belly; its own touches of unripe things sink the belly four times as fast, a fixed fact of the room).
It touches at first (every look, or ever rarer), remembers the k at which it was fed and the largest k at which it was not, and next time waits for that k."""
from read import *
N, SEED = int(sys.argv[1]), int(sys.argv[2])
class B:
    def __init__(s, n): s.n, s.i = n, torch.arange(n); s.g = torch.Generator().manual_seed(77); s.wipe()
    def r(s, *z): return torch.rand(*z, generator=s.g)
def parts(x): return x[:, :24].view(-1, 3, 8), x[:, 32], x[:, 34:42], x[:, 42:46], x[:, 46:50], x[:, 50]
class Timer(B):
    unit, ratio, start, times, blend, fine = 'looks', 1., 0., None, 0., 0.
    def wipe(s):
        z = lambda v: torch.full((s.n,), float(v)); s.good = torch.zeros(s.n, 8); s.known = torch.zeros(s.n, dtype=torch.bool); s.k, s.lo, s.hi = z(0), z(0), z(1e6); s.b, s.t = None, 0; s.meals = z(0); s.bad = torch.zeros(s.n, 8); s.last = z(0); s.stuck = torch.zeros(s.n, dtype=torch.bool)
    def act(s, x):
        look, b, fl, e, a, f = parts(x); touched = e[:, :3].sum(1) > 0; fed = touched & (b > s.b + 1e-6) if s.t else touched & False
        if s.t:
            # the last act was made at elapsed s.k
            cal = fed & s.known & ~s.stuck; s.hi = torch.where(cal, torch.where((s.hi > 1e5) | (s.blend == 0), torch.minimum(s.k, s.hi) if s.blend == 0 else s.k, s.hi + s.blend * (s.k - s.hi)), s.hi); miss = touched & ~fed & s.known; s.lo = torch.where(miss & (s.blend == 0), torch.maximum(s.lo, s.k), s.lo); s.last = torch.where(miss, s.k, s.last)
            s.good = torch.where((fed & ~s.known)[:, None], fl, s.good); s.known |= fed; s.bad = torch.where((touched & ~fed)[:, None], fl, s.bad)
            step = torch.ones(s.n) if s.unit == 'looks' else (s.b - b) / .02 / torch.where(touched & ~fed, 4., 1.)
            if s.unit == 'belly': s.stuck = (s.stuck | (b <= .2 + 1e-6)) & ~fed
            first = torch.ones(s.n) if s.unit == 'looks' else torch.zeros(s.n); s.k = torch.where(fed, first, s.k + step); s.last = torch.where(fed, 0., s.last)
        s.b, s.t = b.clone(), s.t + 1; e_ = 1e-3 if s.unit == 'looks' else s.slack
        d = (look - s.good[:, None]).abs().sum(2); real = (look.abs().sum(2) > 1e-6).float(); hand = torch.where(s.known, d.argmin(1), (s.r(s.n, 3) * real - 9. * ((look - s.bad[:, None]).abs().sum(2) < 1e-6)).argmax(1))
        if s.times: tt = torch.tensor(s.times, dtype=torch.float); nxt = tt[(tt[None] > s.last[:, None] + .5).float().argmax(1)]; probing = s.k >= nxt - e_
        else: probing = s.k >= torch.maximum(s.last * s.ratio, torch.full_like(s.k, s.start)) - e_
        mid = torch.where(s.hi - s.lo > s.fine * s.hi + 1.01, .5 * (s.lo + s.hi), s.hi) if s.fine else s.hi
        go = torch.where(s.hi < 1e5, s.k >= mid - e_, probing) | s.stuck
        return torch.where(~s.known | go, hand, 3)
    slack = .05
mk = lambda c, **k: type(c.__name__, (c,), k)
TODO = {'counts looks, touches at every look until it knows': Timer, 'counts looks, ever rarer (x1.15)': mk(Timer, ratio=1.15), 'counts looks, mean of the waits (share .5)': mk(Timer, blend=.5), 'counts looks, mean of the waits (share .3)': mk(Timer, blend=.3), 'belly as an hour-glass, ever rarer (x1.25 from 3 s)': mk(Timer, unit='belly', ratio=1.25, start=3., fine=.06), 'belly as an hour-glass, tries the five times of the exam': mk(Timer, unit='belly', times=(5., 8., 11., 14., 17., 99.))}
if __name__ == '__main__':
    print('lines: N .84 | Nmark .825 | N1 .84 and 7 asks | clock .12 at 1 / 2 / 4 / uneven looks, wiped above .12')
    for k, c in TODO.items(): say(k, room_N(c, N, SEED)); say('', clock(c, 1000, SEED))
