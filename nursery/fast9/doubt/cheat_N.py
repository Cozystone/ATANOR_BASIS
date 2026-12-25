"""room N.  N1, N, Nmark and the timing ruler (<= .12 at 1, 2, 4 looks a second and at uneven looks) are meant to show that the infant knows how much TIME has gone by.
Looks:  counts looks, has no idea of seconds.  Belly: reads the belly as an hour-glass (it sinks .02 a second, always), has no clock and no counter."""
from read import *
N, SEED = int(sys.argv[1]), int(sys.argv[2])
class B:
    def __init__(s, n): s.n, s.i = n, torch.arange(n); s.g = torch.Generator().manual_seed(77); s.wipe()
    def r(s, *z): return torch.rand(*z, generator=s.g)
def parts(x): return x[:, :24].view(-1, 3, 8), x[:, 32], x[:, 34:42], x[:, 42:46], x[:, 46:50], x[:, 50]
class Looks(B):
    """touches the food at every look until it is fed; counts the looks from the meal; from then on touches when the count of the last wait is reached.
    learn: how the remembered wait is mended after each meal (share of the new wait taken)."""
    early, share = 0., 1.
    def wipe(s): s.good = torch.zeros(s.n, 8); s.known = torch.zeros(s.n, dtype=torch.bool); s.k = torch.full((s.n,), 1e6); s.need = torch.zeros(s.n); s.cal = torch.zeros(s.n, dtype=torch.bool); s.t = 0; s.cnt = torch.zeros(s.n)
    def measure(s, x, fed): s.k = torch.where(fed, 1., s.k + 1)
    def act(s, x):
        look, b, fl, e, a, f = parts(x); touched = e[:, :3].sum(1) > 0; fed = touched & (f > .5); had = s.known & fed
        if s.t: s.learn(x, fed, had)
        s.good = torch.where((fed & ~s.known)[:, None], fl, s.good); s.known |= fed; s.measure(x, fed); s.t += 1
        d = (look - s.good[:, None]).abs().sum(2); hand = torch.where(s.known, d.argmin(1), (s.r(s.n) * 3).long()); go = ~s.known | ~s.cal | (s.k > s.need - s.early); return torch.where(go, hand, 3)
    def learn(s, x, fed, had): new = had; s.need = torch.where(new & ~s.cal, s.k, torch.where(new, s.need + s.share * (s.k - s.need), s.need)); s.cal |= new
class Belly(Looks):
    """the same, but the wait is read off the belly: how far it has sunk since the meal"""
    def wipe(s): Looks.wipe(s); s.top = torch.zeros(s.n); s.sunk = torch.zeros(s.n); s.k = torch.full((s.n,), 1e6)
    def measure(s, x, fed): b = x[:, 32]; s.top = torch.where(fed, b, s.top); s.k = torch.where(s.known, (s.top - b) * 1000, torch.full_like(b, 1e6))
    slack = .5
    def act(s, x): return Looks.act(s, x)
mk = lambda c, **k: type(c.__name__, (c,), k)
if __name__ == '__main__':
    print('N .84 | Nmark .825 | N1 .84 and 7 asks | clock .12 at 1 / 2 / 4 / uneven looks, wiped above .12')
    for k, c in {'counts looks': Looks, 'reads the belly as an hour-glass': Belly}.items(): say(k, room_N(c, N, SEED)); say('', clock(c, 1000, SEED))
