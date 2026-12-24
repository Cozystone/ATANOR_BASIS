"""check-G, own code (12-25). Room G, the record of what a being lived, simple ways of living, and the infant's net, written anew from the rules in infant2.py (WG, Base.step) and flock.fwd.
Nothing is imported from the nursery nor from tmp/g3wf/room-G."""
import os, math
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch
torch.set_num_threads(4)
assert not torch.cuda.is_available()
GAIN, DRAIN, BEATS = .15, .05, 64
OUT = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/out/'
def whole(s): return 1 - (1 - s) ** 2


class Room:
    """n lives of a list of m things. Neighbours only before `far_at`, any two things after it. better thing +.15, worse one -.15, empty place 0."""
    def __init__(s, n, seed, m=6, floor=.2, far_at=44):
        s.g = torch.Generator().manual_seed(seed); s.n, s.m, s.floor, s.far_at = n, m, floor, far_at
        x = torch.randn(n, m, 8, generator=s.g); s.base = x / x.norm(dim=2, keepdim=True)
        s.store = torch.full((n,), .5); s.alive = torch.ones(n, dtype=torch.bool); s.told = torch.zeros(n, m, dtype=torch.bool); s.i = torch.arange(n)

    def pair(s, t):
        if t < s.far_at:
            lo = torch.randint(0, s.m - 1, (s.n,), generator=s.g); hi = lo + 1
        else:
            a = torch.randint(0, s.m, (s.n,), generator=s.g); b = (a + 1 + torch.randint(0, s.m - 1, (s.n,), generator=s.g)) % s.m
            lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        ask = (hi - lo > 1) & (lo > 0) & (hi < s.m - 1) & ~s.told[s.i, lo] & ~s.told[s.i, hi] & (t >= s.far_at)
        if t >= s.far_at: s.told[s.i, lo] = True; s.told[s.i, hi] = True
        return lo, hi, ask

    def scene(s, lo, hi):
        """what stands where: at[:,0] place of the better thing, at[:,1] of the worse, at[:,2] the empty place"""
        n = len(lo); at = torch.rand(n, 3, generator=s.g).argsort(1); look = torch.zeros(n, 3, 8); i = torch.arange(n)
        look[i, at[:, 0]] = s.base[i, lo]; look[i, at[:, 1]] = s.base[i, hi]
        return look, at

    def feel(s, dv):
        """the belly after an outcome; returns the change of wholeness"""
        old = whole(s.store); new = (s.store + dv - DRAIN).clamp(s.floor, 1.) * s.alive
        r = (whole(new) - old) * s.alive; s.store = new; s.alive = s.alive & (new > 0); return r


class Record:
    """what happened to each of the m things, taken by itself. took: 0 the better, 1 the worse, 2 the empty place, 3 rest"""
    def __init__(s, n, m):
        z = lambda v=0.: torch.full((n, m), v); s.n, s.m, s.i = n, m, torch.arange(n)
        s.sum, s.cnt, s.hurt, s.fed, s.shown, s.left = z(), z(), z(), z(), z(), z()
        s.last_hurt, s.last_fed, s.last_taken, s.last_left, s.last_shown = z(-1.), z(-1.), z(-1.), z(-1.), z(-1.)
        s.first_hurt, s.first_fed, s.first_left, s.first_shown = z(99.), z(99.), z(99.), z(99.)
        s.first_out, s.last_out, s.mid, s.felt, s.last_felt = z(), z(), z(), z(), z()
        s.mov = {a: z() for a in (.1, .3, .5, .7)}
        s.won = torch.zeros(n, m, m)      # won[a, b]: how often a was SEEN to be the better one against b (either was touched)

    def note(s, t, lo, hi, took, r, live=None):
        live = torch.ones(s.n, dtype=torch.bool) if live is None else live; i = s.i[live]; lo, hi, took, r = lo[live], hi[live], took[live], r[live]
        for w in (lo, hi):
            s.shown[i, w] += 1; s.last_shown[i, w] = t; s.first_shown[i, w] = torch.minimum(s.first_shown[i, w], torch.tensor(float(t)))
        for k, out in ((0, 1.), (1, -1.)):
            c = took == k; j = i[c]; me = (lo if k == 0 else hi)[c]; ot = (hi if k == 0 else lo)[c]
            new = s.cnt[j, me] == 0; s.first_out[j[new], me[new]] = out; s.last_out[j, me] = out
            s.sum[j, me] += out; s.cnt[j, me] += 1; s.last_taken[j, me] = t; s.felt[j, me] += r[c]; s.last_felt[j, me] = r[c]
            if k == 0: s.fed[j, me] += 1; s.last_fed[j, me] = t; s.first_fed[j, me] = torch.minimum(s.first_fed[j, me], torch.tensor(float(t))); s.won[j, me, ot] += 1
            else: s.hurt[j, me] += 1; s.last_hurt[j, me] = t; s.first_hurt[j, me] = torch.minimum(s.first_hurt[j, me], torch.tensor(float(t))); s.won[j, ot, me] += 1
            for a, v in s.mov.items(): v[j, me] += a * (out - v[j, me])
            s.left[j, ot] += 1; s.last_left[j, ot] = t; s.first_left[j, ot] = torch.minimum(s.first_left[j, ot], torch.tensor(float(t)))

    def mean(s): return s.sum / s.cnt.clamp(min=1)

    def misled(s, lo, hi): m = s.mean(); return m[s.i, lo] < m[s.i, hi]

    def four(s, lo, hi):
        """mean, times hurt, last hurt, moving mean (halves) all point at the worse one"""
        i = s.i; m = s.mean(); return (m[i, lo] < m[i, hi]) & (s.hurt[i, lo] > s.hurt[i, hi]) & (s.last_hurt[i, lo] > s.last_hurt[i, hi]) & (s.mov[.5][i, lo] < s.mov[.5][i, hi])


# ------------------------------------------------------------------ simple ways of living: a worth for every thing, take the higher, dice when equal
def partners(rec):
    """the mean outcome of the things each thing was SEEN beside (weighted by nothing: each partner once)"""
    met = ((rec.won + rec.won.transpose(1, 2)) > 0).float(); return (met @ rec.mean()[..., None])[..., 0] / met.sum(2).clamp(min=1)

def ideal(rec):
    """pairs by heart and chaining: how much is known to lie below a thing minus how much above it is wrong in general; so the relation itself is closed"""
    R = (rec.won > 0).float()
    for _ in range(3): R = ((R + R @ R) > 0).float()
    return R

HABITS = {
    'dice': lambda r: torch.zeros(r.n, r.m),
    'mean outcome': lambda r: r.mean(),
    'mean felt change': lambda r: r.felt / r.cnt.clamp(min=1),
    'net wins': lambda r: r.sum,
    'last outcome': lambda r: r.last_out,
    'first outcome': lambda r: r.first_out,
    'shun what ever hurt': lambda r: -(r.hurt > 0).float(),
    'what fed last': lambda r: r.last_fed,
    'what fed most often': lambda r: r.fed,
    'what I took last': lambda r: r.last_taken,
    'shun what hurt last': lambda r: -r.last_hurt,
    'shun most often hurt': lambda r: -r.hurt,
    'first - .4 hurts': lambda r: r.first_out - .4 * r.hurt,
    'first - .7 hurts': lambda r: r.first_out - .7 * r.hurt,
    'RW chosen .1': lambda r: r.mov[.1],
    'RW chosen .3': lambda r: r.mov[.3],
    'RW chosen .5': lambda r: r.mov[.5],
    'value transfer k=.5': lambda r: r.mean() + .5 * partners(r),
    'value transfer k=1': lambda r: r.mean() + partners(r),
}


class Delta:
    """a worth a thing, mended by the error. two=share of the correction given to the thing left standing; pair=True: the error is of the predicted difference"""
    def __init__(s, n, m, a, two=1., pair=True, ah=None, keep=1.): s.V = torch.zeros(n, m); s.a, s.ah, s.two, s.pair, s.keep, s.i = a, a if ah is None else ah, two, pair, keep, torch.arange(n)
    def note(s, lo, hi, took):
        s.V *= s.keep
        for k, out in ((0, 1.), (1, -1.)):
            c = took == k; j = s.i[c]; me = (lo if k == 0 else hi)[c]; ot = (hi if k == 0 else lo)[c]
            e = out - s.V[j, me] + (s.V[j, ot] if s.pair else 0.); a = s.a if k == 0 else s.ah; s.V[j, me] += a * e; s.V[j, ot] -= s.two * a * e
    def worth(s): return s.V


def choose(V, lo, hi, g):
    """0 the better, 1 the worse; dice when equal"""
    i = torch.arange(len(lo)); a, b = V[i, lo], V[i, hi]; return torch.where(a == b, (torch.rand(len(lo), generator=g) < .5).long(), (a < b).long())

def by_heart(rec, V, lo, hi, g):
    i = torch.arange(len(lo)); up, dn = rec.won[i, lo, hi] > 0, rec.won[i, hi, lo] > 0; return torch.where(up, 0, torch.where(dn, 1, choose(V, lo, hi, g)))


class Tally:
    def __init__(s): s.d = {}
    def add(s, k, hit, on): a = s.d.setdefault(k, [0., 0.]); a[0] += float((hit & on).sum()); a[1] += float(on.sum())
    def get(s, k): a = s.d.get(k, [0., 0.]); return a[0] / max(1., a[1])
    def n(s, k): return s.d.get(k, [0., 0.])[1]
    def se(s, k): p = s.get(k); return math.sqrt(max(p * (1 - p), 1e-9) / max(1., s.n(k)))


# ------------------------------------------------------------------ the infant's net, one brain, n lives
class Brain:
    """core 176 (GRU), sheet 12 x 24 mended by its own error, wishes for three places and rest"""
    def __init__(s, file, n, after=None, gifts=None):
        p = {k: v.float() for k, v in torch.load(file, weights_only=True, map_location='cpu').items()}; s.p, s.n = p, n
        s.after = p.get('after.weight') if after is None else after      # 24 x 24, the scene before
        s.gain = p.get('gain.weight') if (gifts is None or gifts & 4) else None
        s.clear()
    def clear(s): s.h = torch.zeros(s.n, 176); s.S = torch.zeros(s.n, 12, 24); s.last = torch.zeros(s.n, 24)
    def copy(s): return s.h.clone(), s.S.clone(), s.last.clone()
    def put(s, st): s.h, s.S, s.last = (x.clone() for x in st)
    def beat(s, look, store, felt, keep_last=True):
        """look n x 3 x 8; felt n x 17. returns the wishes n x 4 (three places, rest) before the bound on strength (which never changes their order)"""
        p = s.p; n = len(look); x = torch.cat([look.reshape(n, 24), torch.zeros(n, 8), store[:, None], torch.zeros(n, 1), felt], 1)
        a = x @ p['cell.weight_ih_l0'].T + p['cell.bias_ih_l0']; b = s.h @ p['cell.weight_hh_l0'].T + p['cell.bias_hh_l0']
        r, z = torch.sigmoid(a[:, :176] + b[:, :176]), torch.sigmoid(a[:, 176:352] + b[:, 176:352]); c = torch.tanh(a[:, 352:] + r * b[:, 352:]); s.h = c + z * (s.h - c); h = s.h
        s.x = torch.cat([h, x], 1); pre = s.x @ p['pre.weight'].T + p['pre.bias']
        if s.after is not None: pre = pre + s.last @ s.after.T
        pre = torch.tanh(pre) / math.sqrt(24); g, keep = torch.sigmoid(h @ p['gate.weight'].T + p['gate.bias']).unbind(1); post = torch.tanh(h @ p['post.weight'].T + p['post.bias']); s.g, s.keep = g, keep
        err = post - torch.einsum('nqp,np->nq', s.S, pre); s.S = s.S * keep[:, None, None] + torch.einsum('n,nq,np->nqp', 2 * g, err, pre)
        w = s.wish(look)
        if keep_last: s.last = look.reshape(n, 24)
        return w
    def wish(s, look):
        p = s.p; h = s.h; n = len(look); q = torch.einsum('nqp,nkp->nkq', s.S, look @ p['look.weight'].T)
        t = look @ p['see.weight'].T + p['see.bias'] + p['where'] + (torch.cat([h, torch.zeros(n, 8)], 1) @ p['ctx.weight'].T)[:, None] + q @ p['read.weight'].T; t = torch.tanh(t)
        if s.gain is not None: t = t * (1 + torch.tanh(h @ s.gain.T))[:, None]
        o = torch.tanh(h @ p['act.0.weight'].T + p['act.0.bias']) @ p['act.2.weight'].T + p['act.2.bias']; w = o.view(n, 4, 2)[..., 0].clone(); w[:, :3] += (t @ p['thing.1.weight'].T + p['thing.1.bias'])[..., 0]; return w

def felt(look, a, r):
    """what is known of the beat before: the look reached, where the act led, which act it was (hands are straight in room G), the change of wholeness times ten"""
    n = len(a); f = torch.zeros(n, 17); i = torch.arange(n); on = a < 3; f[i[on], :8] = look[i[on], a[on]]; f[i, 8 + a] = 1.; f[i, 12 + a] = 1.; f[:, 16] = r * 10; return f
