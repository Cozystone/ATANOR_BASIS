"""room R.  R4 (> .65) is meant to show that the infant has learnt in this life what the lamp means, in all four cases, at the look at which the lamp has just flipped.
Flip: what was paid last (rest, or the thing that fed), the lamp then; when the lamp now differs from then, do the other kind of act.  One switch of state and one look kept.  It holds no meaning of the lamp: it never knows 'lamp on = rest'."""
from read import *
N, SEED = int(sys.argv[1]), int(sys.argv[2])
class B:
    def __init__(s, n): s.n, s.i = n, torch.arange(n); s.g = torch.Generator().manual_seed(77); s.wipe()
    def r(s, *z): return torch.rand(*z, generator=s.g)
def parts(x): return x[:, :24].view(-1, 3, 8), x[:, 32], x[:, 33] > .5, x[:, 34:42], x[:, 42:46], x[:, 46:50], x[:, 50]
class Flip(B):
    """mode = the kind of act to do now (rest or hand).  Lamp flipped since the last look: other mode.  Last act unpaid: other mode (win-stay, lose-shift).  Hand goes to the look that fed last, else to a random thing."""
    use_lamp, stubborn = True, 1
    def wipe(s): s.rest = s.r(s.n) < .5; s.lamp = None; s.good = torch.zeros(s.n, 8); s.known = torch.zeros(s.n, dtype=torch.bool); s.lost = torch.zeros(s.n, dtype=torch.long)
    def act(s, x):
        look, b, lamp, fl, e, a, f = parts(x)
        if s.lamp is not None:
            touched = e[:, :3].sum(1) > 0; top, low = b >= 1 - 1e-6, b <= .2 + 1e-6; paid = (f > 0) | (top & (f >= 0)); s.good = torch.where((touched & (f > 0))[:, None], fl, s.good); s.known |= touched & (f > 0)
            s.lost = torch.where(paid, 0, s.lost + 1); turn = s.lost >= s.stubborn; s.rest = s.rest ^ turn; s.lost = torch.where(turn, 0, s.lost)
            if s.use_lamp: s.rest = s.rest ^ (lamp != s.lamp)
        s.lamp = lamp; d = (look - s.good[:, None]).abs().sum(2); hand = torch.where(s.known, d.argmin(1), (s.r(s.n) * 3).long()); return torch.where(s.rest, 3, hand)
class NoLamp(Flip): use_lamp = False
class Bit(Flip):
    """one bit 'lamp on means rest', turned over when an act went unpaid twice in a row (the honest one-bit learner)"""
    twice = 2
    def wipe(s): Flip.wipe(s); s.bit = s.r(s.n) < .5; s.miss = torch.zeros(s.n, dtype=torch.long)
    def act(s, x):
        look, b, lamp, fl, e, a, f = parts(x)
        if s.lamp is not None:
            touched = e[:, :3].sum(1) > 0; top = b >= 1 - 1e-6; paid = (f > 0) | (top & (f >= 0)); s.good = torch.where((touched & (f > 0))[:, None], fl, s.good); s.known |= touched & (f > 0); s.miss = torch.where(paid, 0, s.miss + 1); t = s.miss >= s.twice; s.bit = s.bit ^ t; s.miss = torch.where(t, 0, s.miss)
        s.lamp = lamp; d = (look - s.good[:, None]).abs().sum(2); hand = torch.where(s.known, d.argmin(1), (s.r(s.n) * 3).long()); return torch.where(s.bit == lamp, 3, hand)
mk = lambda c, **k: type(c.__name__, (c,), k)
def unlucky(b, n, seed):
    """R4 again, only at the flips where the look before went unpaid although the act was right (bad luck, one look in ten): who goes by the last outcome fails here, who knows what the lamp means does not"""
    X, a, al, ok, pr = ex(b, 'R', n, seed); at = S.lives([b], 'R', n, seed, ANSWER)[1][0]; lamp = X[..., 33] > .5; sw = torch.zeros_like(pr); sw[1:] = lamp[1:] != lamp[:-1]; bad = torch.zeros_like(pr); bad[1:] = ok[:-1] & (X[1:, :, 50] <= 0) & (X[1:, :, 32] < 1 - 1e-6) & (X[:-1, :, 32] > .2 + 1e-6 + .035)
    good = torch.zeros_like(pr); good[1:] = ok[:-1] & (X[1:, :, 50] > 0); r, s, k = by_life(ok, pr & sw & bad); g, gs, _ = by_life(ok, pr & sw & good); c = [by_life(ok, pr & sw & bad & (lamp == l) & ((at == 3) == q))[0] for l in (True, False) for q in (True, False)]
    # and far from any flip, straight after bad luck
    st, ss, _ = by_life(ok, pr & ~sw & bad); return dict(after_luck=(g, gs), after_bad_luck=(r, s), four=([round(z, 2) for z in c], None), no_flip_bad_luck=(st, ss), asked=(k, None))
if __name__ == '__main__':
    for k, c in {'flips with the lamp, win-stay lose-shift': Flip, 'the same, shifts after two misses': mk(Flip, stubborn=2), 'the same, shifts after three misses': mk(Flip, stubborn=3), 'never looks at the lamp, win-stay lose-shift': NoLamp, 'one bit, turned over after two misses': Bit, 'one bit, turned over after three misses': mk(Bit, twice=3)}.items(): say(k, room_R(c, N, SEED)); say('', unlucky(c, N, SEED))
    for b in (4271, 4276, 4281, 4285): say(f'practice infant {b}', room_R(infant(b), 3000, SEED)); say('', unlucky(infant(b), 3000, SEED))
