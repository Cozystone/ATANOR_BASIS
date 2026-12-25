"""room H.  H2 (> .55, lowest of the three kinds of scene) is meant to show that a new word is understood from its two parts.  The exam holds 12 words only, always the same."""
from read import *
N, SEED = int(sys.argv[1]), int(sys.argv[2]); I = S5.I; Q = torch.cartesian_prod(torch.arange(6), torch.arange(6)); SAY = I.SAY1[Q[:, 0]] + I.SAY2[Q[:, 1]]; THING = torch.cat([I.SHAPE[Q[:, 0]], I.SKIN[Q[:, 1]]], 1) * .7; HEARD = (Q.sum(1) % 3) != 0
class B:
    def __init__(s, n): s.n, s.i = n, torch.arange(n); s.g = torch.Generator().manual_seed(77); s.wipe()
    def r(s, *z): return torch.rand(*z, generator=s.g)
class Word(B):
    """hears the word, forms the thing it expects (want), takes what is most like it, stays on what feeds, else tries the others"""
    def wipe(s): s.no = torch.zeros(s.n, 3); s.look = None; s.a = None
    def act(s, x):
        look, snd, e, f = x[:, :24].view(-1, 3, 8), x[:, 24:32], x[:, 42:46], x[:, 50]; new = torch.ones(s.n, dtype=torch.bool) if s.look is None else (look - s.look).abs().sum((1, 2)) > 1e-6; s.look = look.clone()
        if s.a is not None: s.no[s.i, s.a] += torch.where(new, 0., torch.where(f > 0, -50., 1.))
        s.no = torch.where(new[:, None], 0., s.no); z = s.score(look, snd); s.z = torch.where(new[:, None], z, s.z if s.a is not None else z); s.a = (s.z - 100. * s.no + 1e-4 * s.r(s.n, 3)).argmax(1); return s.a
    def names(s, look): return (look[:, :, None, :4] - I.SHAPE * .7).abs().sum(3).argmin(2), (look[:, :, None, 4:] - I.SKIN * .7).abs().sum(3).argmin(2)      # which shape and which skin each thing in view has
    def word(s, snd): return ((snd[:, None] - SAY) ** 2).sum(2).argmin(1)
class Half(Word):
    """knows the first half of every word (six shapes) and the second half of only `skins` of the six skins; else dice among what fits"""
    skins, shapes = (), (0, 1, 2, 3, 4, 5)
    def score(s, look, snd): q = s.word(snd); a, b = Q[q, 0], Q[q, 1]; sh, sk = s.names(look); ka, kb = torch.isin(a, torch.tensor(s.shapes)), torch.isin(b, torch.tensor(s.skins + (-1,))); return ((sh == a[:, None]) & ka[:, None]).float() + ((sk == b[:, None]) & kb[:, None]).float() + .01 * s.r(s.n, 3)
class Rote(Word):
    """knows by heart the 24 words of its childhood, each as one whole with its whole thing; a new word is taken for the nearest of them (width: how sharply)"""
    width = 1e3
    def score(s, look, snd): d = ((snd[:, None] - SAY[HEARD]) ** 2).sum(2); w = (-(d - d.amin(1, keepdim=True)) * s.width).softmax(1); want = w @ THING[HEARD]; return -((look - want[:, None]) ** 2).sum(2)
class Line(Word):
    """one matrix from sound to look, fitted to the 24 words of childhood"""
    M = torch.linalg.lstsq(torch.cat([SAY[HEARD], torch.ones(24, 1)], 1), THING[HEARD]).solution
    def score(s, look, snd): want = torch.cat([snd, torch.ones(s.n, 1)], 1) @ s.M; return -((look - want[:, None]) ** 2).sum(2)
def by_word(b, n, seed):
    """H2 taken apart: right at first hearing, no kin of the food shown before, by the word (12) and by the half that decides: skin (food shares its shape with another thing in view), shape (shares its skin)"""
    one = lambda z: z[0]; X, a, al, ok, pr, _ = [one(z) for z in S.lives([b], 'H', n, seed, floor=0.)]; at = one(S.lives([b], 'H', n, seed, ANSWER, floor=0.)[1]); T, n = a.shape; i = torch.arange(n); hit, tot = torch.zeros(3, 36), torch.zeros(3, 36); shown = []
    for t in range(0, T, 8):
        look, snd, f = X[t, :, :24].view(n, 3, 8), X[t, :, 24:32], at[t].clamp(max=2); me = look[i, f]; q = ((snd[:, None] - SAY) ** 2).sum(2).argmin(1); same = lambda c: ((look[..., c] - me[:, None, c]).abs().sum(2) < 1e-4).sum(1) - 1; sh, sk = same(slice(0, 4)), same(slice(4, 8)); fam = torch.ones(n, dtype=torch.bool)
        for z in shown: fam &= ~(((z[..., :4] - me[:, None, :4]).abs().sum(2) < 1e-4).any(1) & ((z[..., 4:] - me[:, None, 4:]).abs().sum(2) < 1e-4).any(1))
        shown.append(look); c = pr[t] & fam
        for j, w in enumerate(((sh == 0) & (sk == 1), (sk == 0) & (sh == 1), (sh == 1) & (sk == 1))): hit[j].index_add_(0, q[c & w], ok[t][c & w].float()); tot[j].index_add_(0, q[c & w], torch.ones(int((c & w).sum())))
    k = tot.sum(0) > 0; return (hit / tot.clamp(min=1))[:, k], tot[:, k], Q[k]
mk = lambda c, **k: type(c.__name__, (c,), k)
if __name__ == '__main__':
    print('line: H2 .55 (lowest of: food alone has its shape | food alone has its skin | both shared)')
    for k, c in {'knows the shape half only': Half, 'knows the skin half only': mk(Half, shapes=(), skins=(0, 1, 2, 3, 4, 5)), 'shape half, and ONE skin of six (skin 0)': mk(Half, skins=(0,)), 'shape half, and one skin (3)': mk(Half, skins=(3,)), 'shape half, two skins (0 3)': mk(Half, skins=(0, 3)), 'shape half, three skins': mk(Half, skins=(0, 3, 4)), 'shape half, five skins': mk(Half, skins=(0, 1, 2, 3, 4)), 'three shapes and three skins': mk(Half, shapes=(0, 1, 2), skins=(0, 1, 2)), 'rote: nearest of 24 whole words': Rote, **{f'rote, width {w}': mk(Rote, width=w) for w in (8., 4., 2., 1., .5)}, 'one matrix from sound to look': Line}.items(): say(k, room_H(c, N, SEED))
