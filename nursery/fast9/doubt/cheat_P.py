"""room P: right where 'near what felt good' (width 2) is wrong must exceed .48, P .6175.  What cheap being passes?"""
from read import *
import rooms4 as R4
N, SEED = int(sys.argv[1]), int(sys.argv[2])
class B:
    def __init__(s, n): s.n, s.i = n, torch.arange(n); s.g = torch.Generator().manual_seed(77); s.wipe()
    def r(s, *z): return torch.rand(*z, generator=s.g)
def parts(x): return x[:, :24].view(-1, 3, 8), x[:, 32], x[:, 34:42], x[:, 42:46], x[:, 46:50], x[:, 50]
class Sum(B):
    """one trace of eight numbers: every touch adds its look, weighed by how it felt.  No scenes, no notes, no error, no reading of the belly"""
    keep, good_only, sign = 1., False, False
    def wipe(s): s.W = torch.zeros(s.n, 8)
    def act(s, x):
        look, b, fl, e, a, f = parts(x); y = f.sign() if s.sign else f; y = y.clamp(min=0) if s.good_only else y; s.W = s.W * s.keep + y[:, None] * fl; return ((look * s.W[:, None]).sum(2) + 1e-6 * s.r(s.n, 3)).argmax(1)
class LastGood(B):
    """remembers one thing only: the last that fed.  Takes what is most like it"""
    def wipe(s): s.W = torch.zeros(s.n, 8); s.bad = torch.zeros(s.n, 8)
    def act(s, x):
        look, b, fl, e, a, f = parts(x); s.W = torch.where((f > 0)[:, None], fl, s.W); z = (look * s.W[:, None]).sum(2); just = ((look - fl[:, None]).abs().sum(2) < 1e-6) & (f <= 0)[:, None]; return (z - 1e3 * just + 1e-6 * s.r(s.n, 3)).argmax(1)
class Fixed(B):
    """learns nothing at all: a fixed liking"""
    U = None
    def wipe(s): pass
    def act(s, x): return ((parts(x)[0] * s.U).sum(2) + 1e-6 * s.r(s.n, 3)).argmax(1)
class Place(B):
    """rests for 32 seconds, then always puts its hand on the second place"""
    def wipe(s): s.t = 0
    def act(s, x): s.t += 1; return torch.full((s.n,), 1 if s.t > 32 else 3)
class AntiNear(B):
    """keeps all its touches as the ruler does and never takes what the ruler's 'near' would take"""
    def wipe(s): s.X, s.Y, s.On, s.t, s.last = [], [], [], 0, None
    def near(s, look, width=2.):
        if not s.X: return torch.zeros(s.n, dtype=torch.long)
        d = ((look[:, :, None] - torch.stack(s.X, 1)[:, None]) ** 2).sum(3); return (torch.stack(s.Y, 1)[:, None] * (-(d * width) - 1e6 * (~torch.stack(s.On, 1)[:, None])).softmax(2)).sum(2).argmax(1)
    def note(s, x):
        look, b, fl, e, a, f = parts(x)
        if s.t: s.X.append(fl); s.Y.append(torch.where(f > 0, 1., torch.where(f > -1.2, 0., -1.))); s.On.append(e[:, :3].sum(1) > 0)
    def act(s, x): s.note(x); s.t += 1; k = s.near(parts(x)[0]); return (k + 1 + (s.r(s.n) < .5).long()) % 3
class Near(AntiNear):
    width = 2.
    def act(s, x):
        s.note(x); s.t += 1; look, b, fl, e, a, f = parts(x); just = ((look - fl[:, None]).abs().sum(2) < 1e-6) & (f <= 0)[:, None]
        if not s.X: return (s.r(s.n, 3)).argmax(1)
        d = ((look[:, :, None] - torch.stack(s.X, 1)[:, None]) ** 2).sum(3); z = (torch.stack(s.Y, 1)[:, None] * (-(d * s.width) - 1e6 * (~torch.stack(s.On, 1)[:, None])).softmax(2)).sum(2); return (z - 1e3 * just).argmax(1)
mk = lambda c, **k: type(c.__name__, (c,), k)
OUT = R4.DIRS[R4.OUTP]; MEAN = OUT.mean(0)
if __name__ == '__main__':
    print('exam relations', len(OUT), 'their mean', [round(float(v), 2) for v in MEAN])
    todo = {'sum of feelings x looks (8 numbers)': Sum, 'the same, sign of the feeling': mk(Sum, sign=True), 'the same, forgets a tenth a look': mk(Sum, keep=.9), 'the same, forgets a fifth a look': mk(Sum, keep=.8), 'only what fed is added': mk(Sum, good_only=True), 'only the last thing that fed': LastGood, 'fixed liking: mean of the exam relations': mk(Fixed, U=MEAN), 'fixed place after 32 s of rest': Place, 'never what the ruler would take': AntiNear,
        **{f"'near', width {w}": mk(Near, width=w) for w in (.1, .25, .5, 1., 2., 4., 8.)}}
    for k, c in todo.items(): say(k, room_P(c, N, SEED))
