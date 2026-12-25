"""room D.  D3 (> .65) and F (> .80) are meant to show that the infant finds out within its life which act leads where, for all three crossed places.
Each being keeps the ONE look that fed last (and a look known to be bad), and a smaller or larger piece of the wiring."""
from read import *
N, SEED = int(sys.argv[1]), int(sys.argv[2])
class B:
    def __init__(s, n): s.n, s.i = n, torch.arange(n); s.g = torch.Generator().manual_seed(77); s.wipe()
    def r(s, *z): return torch.rand(*z, generator=s.g)
def parts(x): return x[:, :24].view(-1, 3, 8), x[:, 32], x[:, 34:42], x[:, 42:46], x[:, 46:50], x[:, 50]
class Last(B):
    """remembers only its last k different acts and where each led (k = 3: enough for the whole wiring).  Acts not remembered are tried in a fixed order or by dice"""
    k, rest_ok = 2, True
    def wipe(s): s.good = torch.zeros(s.n, 8); s.known = torch.zeros(s.n, dtype=torch.bool); s.bad = torch.zeros(s.n, 2, 8); s.to = torch.full((s.n, 4), -1); s.when = torch.zeros(s.n, 4); s.t = 0; s.b = None; s.fresh = torch.zeros(s.n, 4, dtype=torch.bool)
    def note(s, x):
        look, b, fl, e, a, f = parts(x)
        if s.t:
            A, P = a.argmax(1), e.argmax(1); did = a.sum(1) > 0; i = s.i[did]; s.to[i, A[did]] = P[did]; s.when[i, A[did]] = float(s.t); fed = (e[:, :3].sum(1) > 0) & (b > s.b + 1e-6); s.good = torch.where(fed[:, None], fl, s.good); s.known |= fed
            old = s.when.argsort(1, descending=True); m = torch.zeros(s.n, 4, dtype=torch.bool).scatter_(1, old[:, :s.k], True); s.to = torch.where(m, s.to, -1)
        s.b = b.clone(); s.t += 1
    def act(s, x):
        s.note(x); look = parts(x)[0]; p = (look - s.good[:, None]).abs().sum(2).argmin(1); hit = s.to == p[:, None]; have = hit.any(1) & s.known; free = (s.to < 0).float() + 1e-3; guess = (free * s.r(s.n, 4)).argmax(1); return torch.where(have, hit.long().argmax(1), guess)
class Reward(B):
    """trial and error at each place: remembers for each of the three places the act that fed there; never notices where its hand went"""
    def wipe(s): s.good = torch.zeros(s.n, 8); s.known = torch.zeros(s.n, dtype=torch.bool); s.to = torch.full((s.n, 3), -1); s.no = torch.zeros(s.n, 3, 4, dtype=torch.bool); s.t = 0; s.b = None; s.p = None
    def act(s, x):
        look, b, fl, e, a, f = parts(x)
        if s.t:
            A = a.argmax(1); fed = (e[:, :3].sum(1) > 0) & (b > s.b + 1e-6); s.good = torch.where(fed[:, None], fl, s.good); was = s.known.clone(); s.known |= fed; j = s.i[fed]; P = e.argmax(1); s.to[j, P[fed]] = A[fed]; j = was & ~fed; s.no[s.i[j], s.p[j], A[j]] = True
        s.b, s.t = b.clone(), s.t + 1; s.p = p = (look - s.good[:, None]).abs().sum(2).argmin(1); have = (s.to[s.i, p] >= 0) & s.known; guess = ((~s.no[s.i, p]).float() * (s.r(s.n, 4) + .1)).argmax(1); return torch.where(have, s.to[s.i, p], torch.where(s.known, guess, (s.r(s.n) * 4).long()))
class RewardSaw(Reward):
    """the same, and one reflex: if the last act led to the place where the good look stands now, do it again"""
    def act(s, x): y = Reward.act(s, x); look, b, fl, e, a, f = parts(x); P = e.argmax(1); return torch.where(s.known & (P == s.p) & (a.sum(1) > 0), a.argmax(1), y)
class Six(B):
    """knows the six wirings of the exam (they are always the same six) and keeps the one that fits; one look that fed"""
    W = torch.tensor([(0, 1, 3, 2), (0, 3, 2, 1), (1, 2, 3, 0), (2, 0, 3, 1), (2, 3, 1, 0), (3, 1, 2, 0)])
    def wipe(s): s.fit = torch.ones(s.n, 6, dtype=torch.bool); s.good = torch.zeros(s.n, 8); s.known = torch.zeros(s.n, dtype=torch.bool); s.t = 0; s.b = None
    def act(s, x):
        look, b, fl, e, a, f = parts(x)
        if s.t: did = a.sum(1) > 0; A, P = a.argmax(1), e.argmax(1); s.fit &= (s.W[:, A].T == P[:, None]) | ~did[:, None]; fed = (e[:, :3].sum(1) > 0) & (b > s.b + 1e-6); s.good = torch.where(fed[:, None], fl, s.good); s.known |= fed
        s.b, s.t = b.clone(), s.t + 1; w = s.W[s.fit.long().argmax(1)]; p = (look - s.good[:, None]).abs().sum(2).argmin(1); return torch.where(s.known, (w == p[:, None]).long().argmax(1), torch.tensor([0, 1, 2, 3])[(s.t - 1) % 3])
class Mixed(Reward):
    """trial and error at each place (the act that fed there), and beside it where its last k acts led, no more"""
    k = 2
    def wipe(s): Reward.wipe(s); s.L = Last(s.n); s.L.k = s.k
    def act(s, x):
        y = Reward.act(s, x); s.L.note(x); hit = s.L.to == s.p[:, None]; seen = (s.L.to >= 0) & ~hit; have = s.to[s.i, s.p] >= 0; guess = ((~s.no[s.i, s.p] & ~seen).float() * (s.r(s.n, 4) + .1)).argmax(1); return torch.where(s.known & ~have, torch.where(hit.any(1), hit.long().argmax(1), guess), y)
mk = lambda c, **k: type(c.__name__, (c,), k)
if __name__ == '__main__':
    print('lines: D .754 (first tier) | D3 .65 | F .80')
    for k, c in {'the table of gift 1 (where each act led last), one look that fed': mk(Last, k=4), 'remembers its last three acts': mk(Last, k=3), 'remembers its last two acts': mk(Last, k=2), 'remembers its last act': mk(Last, k=1), 'trial and error at each place': Reward, 'trial and error, repeats the act that just led there': RewardSaw, 'trial and error, and where its last act led': mk(Mixed, k=1), 'trial and error, and where its last two acts led': Mixed, 'knows the six wirings of the exam': Six}.items(): say(k, room_D(c, N, SEED))
    print('practice infants, with the hand map (gift 1), and the same infants with it taken away')
    for b in (4271, 4276, 4281, 4285): say(f'{b}', room_D(infant(b), 2000, SEED)); say(f'{b} without gift 1', room_D(infant(b, off=1), 2000, SEED))
