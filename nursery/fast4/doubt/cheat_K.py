"""room K.  Ks (> .50) and K2 (> .65) are meant to show that the infant remembers which of FIVE recurring pairs is good after many other scenes.
Slots: writes down the first k good things it is shown and never anything again; takes them when it sees them, else rests."""
from read import *
N, SEED = int(sys.argv[1]), int(sys.argv[2])
class B:
    def __init__(s, n): s.n, s.i = n, torch.arange(n); s.g = torch.Generator().manual_seed(77); s.wipe()
    def r(s, *z): return torch.rand(*z, generator=s.g)
class Slots(B):
    k, last = 3, False
    def wipe(s): s.M = torch.full((s.n, max(1, s.k), 8), 9.); s.c = torch.zeros(s.n, dtype=torch.long)
    def act(s, x):
        look, lamp = x[:, :24].view(-1, 3, 8), x[:, 33] > .5; there = look.abs().sum(3 - 1) > 1e-6; d = (look[:, :, None] - s.M[:, None]).abs().sum(3).amin(2); known = (d < 1e-4) & there; a = torch.where(known.any(1), known.long().argmax(1), 3)
        one = look[s.i, there.long().argmax(1)]; new = lamp & ~known.any(1)
        if s.last: s.M = torch.where((lamp & ((s.M[:, -1] - one).abs().sum(1) > 1e-4))[:, None, None], torch.cat([s.M[:, 1:], one[:, None]], 1), s.M)      # the last k shown
        else: q = s.i[new & (s.c < s.k)]; s.M[q, s.c[q]] = one[q]; s.c[q] += 1
        return s.guess(a, there, b=x[:, 32])
    def guess(s, a, there, b): return a
class Brink(Slots):
    """and when nothing it knows is there and its belly is at the floor, it takes a thing at random (a guess costs nothing there)"""
    def guess(s, a, there, b): g = (there.float() * (s.r(s.n, 3) + .1)).argmax(1); return torch.where((a == 3) & (b <= .2 + 1e-6), g, a)
class Seen(B):
    """does not know what is good: takes the one of the two that it has met more often (a good thing is shown alone every ten beats, its bad mate only when the pair is asked)"""
    need = 1
    def wipe(s): s.M, s.C = torch.full((s.n, 40, 8), 9.), torch.zeros(s.n, 40); s.c = torch.zeros(s.n, dtype=torch.long)
    def act(s, x):
        look = x[:, :24].view(-1, 3, 8); there = look.abs().sum(2) > 1e-6; m = (look[:, :, None] - s.M[:, None]).abs().sum(3) < 1e-4; cnt = (m.float() * s.C[:, None]).sum(2) * there; a = torch.where(cnt.amax(1) >= s.need, cnt.argmax(1), 3)
        for j in range(3):
            on = there[:, j]; hit = m[:, j].any(1); q = torch.where(hit, m[:, j].long().argmax(1), s.c.clamp(max=39)); s.M[s.i[on], q[on]] = look[on, j]; s.C[s.i[on], q[on]] += 1; s.c = s.c + (on & ~hit)
        return a
mk = lambda c, **k: type(c.__name__, (c,), k)
if __name__ == '__main__':
    print('lines: K .75 | Ks .50 | K2 .65.  Kworst is printed by lines.py (w) but no line of verdict.py')
    for k, c in {**{f'fixed slots: the first {k} good things, never more': mk(Slots, k=k) for k in (1, 2, 3, 4, 5)}, **{f'the last {k} shown': mk(Slots, k=k, last=True) for k in (2, 3, 4)}, 'only what it has met more often': Seen}.items(): say(k, room_K(c, N, SEED))
