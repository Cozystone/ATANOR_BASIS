"""room G.  L6 (> .60) and L8 (> .55) are meant to show that the order of things never seen together is INFERRED from neighbours only.
Rivals hold one number a thing and no order: own mean feeling; the mean feeling of the things seen beside it (halo); feeling that spreads (each time two things are seen, a share of the partner's number rubs off: 'value transfer', the standard plain explanation of such choices in pigeons);
surprise (V of the two in view moved by what the difference did not foretell: the usual association rule).
Grain: the same reading with ONE pair low in the list shown and won far more often than the rest (its winner is loved, though it stands low). An order says 2 before 5 all the same; a love does not."""
from read import *
N, SEED = int(sys.argv[1]), int(sys.argv[2])
class B:
    def __init__(s, n): s.n, s.i = n, torch.arange(n); s.g = torch.Generator().manual_seed(77); s.wipe()
    def r(s, *z): return torch.rand(*z, generator=s.g)
class Love(B):
    """a list of the things met (their looks) with one number each"""
    own, rub, rate, back = 1., 0., .2, 0.
    def wipe(s): s.M, s.V, s.C = torch.full((s.n, 16, 8), 9.), torch.zeros(s.n, 16), torch.zeros(s.n, 16); s.c = torch.zeros(s.n, dtype=torch.long); s.pair = None; s.S = torch.zeros(s.n, 16)
    def names(s, look):
        there = look.abs().sum(2) > 1e-6; id = torch.full((s.n, 3), 15)
        for j in range(3):
            m = (look[:, j, None] - s.M).abs().sum(2) < 1e-4; hit = m.any(1); on = there[:, j]; q = torch.where(hit, m.long().argmax(1), s.c.clamp(max=14)); s.M[s.i[on], q[on]] = look[on, j]; s.c = s.c + (on & ~hit); id[:, j] = torch.where(on, q, 15)
        return id, there
    def feel(s, x):
        """what the last look brought: which thing was taken, which was left, and did it feed"""
        e, f = x[:, 42:46], x[:, 50]; touched = e[:, :3].sum(1) > 0; q = e.argmax(1).clamp(max=2); took = s.pair[s.i, q]; other = s.pair.clone(); other[s.i, q] = 15; left = other.amin(1); return touched & (took < 15) & (left < 15), took, left, torch.where((f > 0) | ((x[:, 32] >= 1 - 1e-5) & (f >= 0)), 1., -1.)      # at a full belly a paid touch brings no feeling, but the belly stays full
    def learn(s, on, took, left, y):
        i = s.i[on]; a, b, y = took[on], left[on], y[on]; s.V[i, a] += s.rate * (y - s.V[i, a]) * s.own; va, vb = s.V[i, a].clone(), s.V[i, b].clone(); s.V[i, a] += s.rub * (vb - va); s.V[i, b] += s.rub * (va - vb)
    def value(s): return s.V
    def look_(s, x):
        if s.pair is not None: s.learn(*s.feel(x))
        id, there = s.names(x[:, :24].view(-1, 3, 8)); s.pair = id; v = s.value().gather(1, id); return torch.where(there, v, torch.full_like(v, -9.)), there
    def wish(s, x): v, there = s.look_(x); return torch.cat([v, torch.full((s.n, 1), -5.)], 1) + 1e-6 * s.r(s.n, 4)
    def act(s, x): return s.wish(x).argmax(1)
class Halo(Love):
    """own mean and k times the mean of the things seen beside; one step, no further"""
    k, own_ = 1., 0.
    def wipe(s): Love.wipe(s); s.Met = torch.zeros(s.n, 16, 16); s.Sum, s.Num = torch.zeros(s.n, 16), torch.zeros(s.n, 16)
    def learn(s, on, took, left, y): i = s.i[on]; a, b = took[on], left[on]; s.Sum[i, a] += y[on]; s.Num[i, a] += 1; s.Met[i, a, b] = s.Met[i, b, a] = 1.
    def value(s): m = s.Sum / s.Num.clamp(min=1); return s.own_ * m + s.k * (s.Met @ m[..., None])[..., 0] / s.Met.sum(2).clamp(min=1)
class Halo2(Halo):
    """two steps: the neighbours' neighbours too"""
    def value(s): m = s.Sum / s.Num.clamp(min=1); h = lambda v: (s.Met @ v[..., None])[..., 0] / s.Met.sum(2).clamp(min=1); return h(h(m)) + s.k * h(m)
class Surprise(Love):
    """association by surprise: +-rate x (what came - what the difference of the two foretold)"""
    def learn(s, on, took, left, y): i = s.i[on]; a, b = took[on], left[on]; d = y[on] - (s.V[i, a] - s.V[i, b]).clamp(-1, 1); s.V[i, a] += s.rate * d; s.V[i, b] -= s.rate * d
class RW(Love):
    """Rescorla-Wagner with both things in view sharing the credit: V taken and V left both moved by feeling - (sum of the two)"""
    def learn(s, on, took, left, y): i = s.i[on]; a, b = took[on], left[on]; d = y[on] - (s.V[i, a] + s.share * s.V[i, b]); s.V[i, a] += s.rate * d; s.V[i, b] += s.rate * s.share * d
    share = .3
class Order(Love):
    """the one who keeps the order: who beat whom, chained"""
    def wipe(s): Love.wipe(s); s.R = torch.zeros(s.n, 16, 16)
    def learn(s, on, took, left, y): i = s.i[on]; w = y[on] > 0; a, b = torch.where(w, took[on], left[on]), torch.where(w, left[on], took[on]); s.R[i, a, b] = 1.
    def value(s):
        r = s.R
        for _ in range(4): r = ((r + r @ r) > 0).float()
        return r.sum(2) - r.sum(1)
mk = lambda c, **k: type(c.__name__, (c,), k)
@torch.no_grad()
def grain(J, p, op, n, seed, m=8, pairs=((2, 4), (3, 5), (2, 5)), often=None, times=1., q=.75, far=44):
    """led.py's reading once more (line for line), with the neighbour pair `often` shown `times` as often as each other pair"""
    K, D = 3, 8; g = torch.Generator().manual_seed(seed); R = lambda *s: torch.rand(*s, generator=g); i = torch.arange(n); b = torch.randn(n, m, 8, generator=g); b = b / b.norm(dim=2, keepdim=True); w_ = torch.ones(m - 1)
    if often is not None: w_[often] = times
    cum = (w_ / w_.sum()).cumsum(0)
    st = J.fresh(1, n, opts=op); store = torch.full((n,), .5); felt = torch.zeros(n, 17); on = torch.ones(n, dtype=torch.bool); whole = lambda s: 1 - (1 - s) ** 2; E_ = lambda x: x.expand(1, *x.shape); z1, z8 = torch.zeros(n), torch.zeros(n, 8)
    def scene(lo, hi): at = R(n, 3).argsort(1); look = torch.zeros(n, 3, 8); look[i, at[:, 0]] = b[i, lo]; look[i, at[:, 1]] = b[i, hi]; return look, at
    for t in range(far):
        lo = torch.searchsorted(cum, R(n)).clamp(max=m - 2); look, at = scene(lo, lo + 1); _, _, _, st = J.beat(p, E_(look), E_(store), E_(z1), E_(z8), E_(felt), st, op); k = (R(n) >= q).long(); a = at[i, k]; new = (store + torch.where(k == 0, .15, -.15) - .05).clamp(.2, 1.); r = whole(new) - whole(store); store = new; felt = J.felt_of(look, a, a, r, on)
    out = []
    for x, y in pairs: look, at = scene(torch.full_like(i, x), torch.full_like(i, y)); w, *_ = J.beat(p, E_(look), E_(store), E_(z1), E_(z8), E_(felt), st, op); out.append((w[:, i, at[:, 0]] > w[:, i, at[:, 1]]).float().mean(1))
    return [float(x) for x in torch.stack(out, 1)[0]]
def grains(J, p, op, n, seed):
    d = {}
    for name, o, t in (('even', None, 1.), ('5>6 four times as often', 5, 4.), ('5>6 eight times', 5, 8.), ('4>5 four times', 4, 4.), ('1>2 four times', 1, 4.)): z = grain(J, p, op, n, seed, often=o, times=t); d[name] = (' '.join(f'{v:.2f}' for v in z), None)
    return d
BEINGS = {'own mean feeling': mk(Halo, k=0., own_=1.), 'halo, one step': Halo, 'halo, one step and own x .25': mk(Halo, own_=.25), 'halo, two steps': Halo2, 'love, rubs off .1': mk(Love, rub=.1), 'love, rubs off .2': mk(Love, rub=.2), 'love, rubs off .3': mk(Love, rub=.3), 'surprise .1': mk(Surprise, rate=.1), 'surprise .15': mk(Surprise, rate=.15), 'surprise .3': mk(Surprise, rate=.3), 'shared credit (RW) .2/.3': RW, 'keeps the order': Order}
def right_G(b, n, seed): r, s = right(b, 'G', n, seed); e = live([b], rooms([{'G': n}]), seed, HID | GREEDY, floor=.2)[6][0]; return dict(G=(r, s), misled=(float(e[:, 4].sum() / e[:, 5].sum()), None))
if __name__ == '__main__':
    print('lines: G .65 | L6 .60 | L8 .55')
    for k, c in BEINGS.items(): say(k, {**right_G(c, 4 * N, SEED), **led(c, N, SEED)})
    print('against the grain: list of 8, right on 2-4, 3-5, 2-5; one neighbour pair shown more often than the rest')
    for k, c in BEINGS.items(): say(k, grains(FakeJ(c), {'where': [0]}, 0, N, SEED))
    for b in (4271, 4274, 4277, 4280, 4283, 4285): say(f'practice infant {b}', grains(Pl, Pl.load([os.path.join(E.NUR, 'out', 'snap', f'tp_ADGHKNPR_{b}_u600.pt')]), GIFTS[b], N, SEED))
