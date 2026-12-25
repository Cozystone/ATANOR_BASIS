"""room N, fourth round.  (a) an hour-glass being that passes every line; (b) the give-away: from 24 s on the body burns 0, .5, 2 or 3 times as fast (ripening keeps its seconds); only waits that began after the change are read.
A being that reads its belly reaches out at 1/burn of the ripening time; one that knows time stays at 1."""
from cheat_N2 import *
class Glass(Timer):
    """belly as an hour-glass; when the belly lies on its floor (.2) and tells nothing, a look counts as the mean fall a look so far"""
    unit, slack, times = 'belly', .05, (5., 8., 11., 14., 17., 99.)
    def wipe(s): Timer.wipe(s); s.per = torch.ones(s.n); s.m = torch.zeros(s.n)
    def act(s, x):
        look, b, fl, e, a, f = parts(x); touched = e[:, :3].sum(1) > 0; fed = touched & (b > s.b + 1e-6) if s.t else touched & False
        if s.t:
            cal = fed & s.known; s.hi = torch.where(cal, torch.minimum(s.k, s.hi), s.hi); miss = touched & ~fed & s.known; s.lo = torch.where(miss, torch.maximum(s.lo, s.k), s.lo); s.last = torch.where(miss, s.k, s.last)
            s.good = torch.where((fed & ~s.known)[:, None], fl, s.good); s.known |= fed; s.bad = torch.where((touched & ~fed)[:, None], fl, s.bad)
            step = (s.b - b) / .02 / torch.where(touched & ~fed, 4., 1.); low = b <= .2 + 1e-6; ok = ~low & ~fed & (step > 0); s.m += ok; s.per = torch.where(ok, s.per + (step - s.per) / s.m.clamp(min=1), s.per); step = torch.where(low, s.per, step); s.k = torch.where(fed, 0., s.k + step); s.last = torch.where(fed, 0., s.last)
        s.b, s.t = b.clone(), s.t + 1; d = (look - s.good[:, None]).abs().sum(2); real = (look.abs().sum(2) > 1e-6).float(); hand = torch.where(s.known, d.argmin(1), (s.r(s.n, 3) * real - 9. * ((look - s.bad[:, None]).abs().sum(2) < 1e-6)).argmax(1))
        tt = torch.tensor(s.times); nxt = tt[(tt[None] > s.last[:, None] + .5).float().argmax(1)]; aim = torch.where(s.hi < 1e5, torch.where((s.hi - s.lo > s.fine * s.hi) if s.fine else torch.zeros(s.n, dtype=torch.bool), s.hi - s.back * (s.hi - s.lo), s.hi), nxt); return torch.where(~s.known | (s.k >= aim - s.slack), hand, 3)
    back = .5
def burnt(b, n, seed, times=(0., .5, 1., 2., 3.), flags=0):
    """first touch after a meal over the ripening time (10, 50, 90 %), waits that began at 24 s or later, one look a second and uneven looks"""
    o = torch.zeros(1, dtype=torch.int32); out = {}
    for f in times: E.BURN[0] = (24., f); a = CK.clock([b], o, n, seed, flags=flags)[0]; out[f'x{f:g}'] = (' '.join('%.2f-%.2f-%.2f' % tuple(a[j, 1:4].tolist()) + ('/' if j == 0 else '') for j in (0, 3)), None)
    E.BURN[0] = None; return out
if __name__ == '__main__':
    print('lines: N .84 | Nmark .825 | N1 .84 and 7 asks | clock .12 at 1 / 2 / 4 / uneven looks, wiped above .12')
    for k, c in {'hour-glass': Glass, 'hour-glass, goes a little early': mk(Glass, fine=.12, back=.3), 'hour-glass, middle': mk(Glass, fine=.12)}.items(): say(k, room_N(c, N, SEED)); say('', clock(c, 1500, SEED))
    print('first touch / ripening time, 10-50-90 %, at one look a second / uneven looks, when the body burns x times as fast from 24 s on')
    say('hour-glass', burnt(Glass, 600, SEED)); say('counts looks', burnt(Timer, 600, SEED))
    for b in range(4271, 4287): say(f'practice infant {b}', burnt(infant(b), 600, SEED))
