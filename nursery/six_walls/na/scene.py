"""A place that calls back what was held there (12-30 05:45, seat na ; sixth make 07:40.  The fourth is kept as scene_0700.py, the fifth as scene_0725.py).   No slots, no list, no counting of rooms, nobody says which room it is, nothing is learnt by pushing: two tables of fixed size, everything laid over everything.   An organ given by us (born with it, as people and rats are born with the maps of the hippocampus).
   look -> name of the place -> what was held there.   The 'name' is TAG signs drawn by lot when he first comes to a place (nobody chose it, it means nothing: like the pattern of place cells a new room is given); all names lie over each other in the same table.
   What is seen now (the things in view, in no order) is written in a wide sparse code: half the cells answer to TWO things seen together, half to the whole company of three (pattern separation, as in the dentate gyrus).
   enter   the view calls up a name, noisy and mixed.  It is cleaned (pattern completion, as in CA3): what does not lie in the span of the names given so far is taken away, the signs are kept, three times over.  The clean name calls back what was held there and what the place looked like.  It is taken back in so far as (a) the place is known and (b) it was not in view just now.
   known   the place that comes back looks like what is before him (two of three things are enough: a home where one thing has been changed or has gone is still home; the life seat's break, 07:00) AND the name that came up is one name, not a mixture of several (a room made up of things he knows from many places is no place he knows; 가's break, 06:56)
   leave   when the view changes, the fast memory as it last stood is laid under the name of the place that is gone (the hippocampus answers at the border of an event: Ben-Yakov & Henson 2018), only as firmly as he stayed there.  A place keeps its name only if it looks the same (the whole name came up, not a part of it: more than WHOLE of its length); a home that has changed gets a name of its own and begins with what the old one held, so that a strange room that looks a little like home can never write over home.
   (Teyler & DiScenna 1986; Howard & Kahana 2002; Alme et al. 2014: none looked up again tonight)"""
import torch, math, itertools
P0, SAME = 100., .6
unit = lambda x: x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
hill = lambda x, h, p: x.clamp(0, 1) ** p / (x.clamp(0, 1) ** p + h ** p)
class Cells:      # every cell has a random look of its own for each thing of a company of k, answers to the product of the likenesses, in every order ; few: how many answer at a time
    def __init__(s, k, n, few, g, dev, centre=False):
        s.k = k; s.R = [unit(torch.randn(n, 8, generator=g)) for _ in range(k)]; s.th = s.m = 0.; ref = unit(torch.randn(5000, 3, 8, generator=g)); r = s.raw(ref).flatten(0, 1); s.th = r.kthvalue(int(len(r) * (1 - few)), 0).values; h = s.on(ref); s.m = h.mean(0) if centre else 0.; s.size = float(h.norm(dim=-1).mean()); s.R = [x.to(dev) for x in s.R]; s.th = s.th.to(dev); s.m = s.m.to(dev) if centre else 0.
    def raw(s, L):      # .. K 8 -> .. orders cells
        d = [L @ R.T for R in s.R]; K = L.shape[-2]
        if s.k == 1: return d[0]
        return torch.stack([math.prod(d[j][..., a, :] for j, a in enumerate(o)) for o in itertools.permutations(range(K), s.k)], -2)
    def on(s, L): return (s.raw(L) - s.th).clamp(min=0).sum(-2)
def lay(T, P, c, x, firm):      # put x under c (B n) in the table T (B V n), only where P (B n n) says nothing has been laid yet ; afterwards one part in P0 is left open, however often: no counting
    c = c[:, :, None]; Pc = torch.bmm(P, c); l = torch.bmm(c.mT, Pc).clamp(min=1e-6); f = firm[:, None, None]; T.baddbmm_(x[:, :, None] - torch.bmm(T, c), (Pc / l * f * l.clamp(max=1)).mT); P.baddbmm_(Pc * ((l - 1).clamp(min=0) / l ** 2) * f, Pc.mT, alpha=-1.)
class Scene:
    def __init__(s, st, skip, wide=512, tag=512, few=(.02, .03), fade=.9, seed=5, pic=128, tune=.05, firm=8., alike=.93, whole=.8, doubt=0.):      # st: the fast memory, a tuple of M n ...; skip: (j, a, b) numbers that are of this very moment (what was just felt or heard) and are not laid down
        M, n = st[0].shape[:2]; dev = st[0].device; g = torch.Generator().manual_seed(seed); s.two, s.all, s.one = Cells(2, wide // 2, few[0], g, dev), Cells(3, wide - wide // 2, few[1], g, dev), Cells(1, pic, tune, g, dev, True); s.fade, s.pic, s.firm, s.tag, s.alike, s.whole, s.doubt = fade, pic, firm, tag, alike, whole, doubt      # doubt (10:28, a trial): what comes up weaker than this is not taken back at all ; a number, or one for every row (M n)
        s.shape = [x.shape[2:] for x in st]; s.size = [math.prod(z) for z in s.shape]; V = sum(s.size); s.live = torch.ones(V, dtype=torch.bool, device=dev); o = 0
        for j, z in enumerate(s.size):
            if skip.get(j) == 'all': s.live[o:o + z] = False
            elif j in skip: a, b = skip[j]; s.live[o + a:o + b] = False
            o += z
        z = lambda *k: torch.zeros(*k, device=dev); B = M * n; s.V = V; s.g = torch.Generator().manual_seed(seed + 1); s.lot = None; eye = lambda k: (torch.eye(k, device=dev) * P0).repeat(B, 1, 1)
        s.N, s.PN = z(B, tag, wide), eye(wide); s.T, s.P = z(B, V + pic, tag), eye(tag)      # look -> name | name -> what was held and how it looked | what is still unused of each
        s.at, s.name, s.stay = z(B, wide), z(B, tag), z(B); s.face, s.held, s.just = z(B, pic), z(B, V + pic), z(M, n, wide); s.go, s.known = z(M, n), z(M, n)      # the view he stands before, its name, how long already ; how it looks, the fast memory as it last stood there ; what was in view just now
    def flat(s, st): return torch.cat([x.flatten(2) for x in st], -1).float()
    def back(s, f, st): return tuple(x.reshape(*y.shape).to(y.dtype) for x, y in zip(f.split(s.size, -1), st))
    def seen_as(s, look): return look.float() / (look.float().square().sum(-1, keepdim=True) + .01).sqrt()
    def code(s, look): x = s.seen_as(look); return unit(torch.cat([s.two.on(x) / s.two.size, s.all.on(x) / s.all.size], -1))      # look M n K 8
    def picture(s, look): return unit(s.one.on(s.seen_as(look)) - s.one.m)      # what the view looks like, in no order: M n PIC
    def enter(s, st, look, on=None, dry=False):      # on: M n V, which numbers may be called back (for tests) ; dry: leave no trace (for a question put to a twin)
        c = s.code(look); M, n, w = c.shape; D = s.tag
        if s.lot is not None:      # the mindless twin: whenever the view changes, another address drawn by lot (as many writings, as many callings back, at the same doors)
            if not hasattr(s, 'way'): s.way = torch.arange(w, device=c.device).repeat(M * n, 1); s.saw = torch.zeros(M * n, w, device=c.device)
            t_ = c.reshape(M * n, w); ch = ((t_ * s.saw).sum(1) < SAME) & (t_.sum(1) > 0); way = torch.where(ch[:, None], torch.rand(M * n, w, generator=s.g).argsort(1).to(c.device), s.way); saw = torch.where(ch[:, None], t_, s.saw); c = torch.where(s.lot, t_.gather(1, way).view(M, n, w), c)
            if not dry: s.way, s.saw = way, saw
        q = c.reshape(M * n, w); new = ((q * s.at).sum(1) < SAME) & (q.sum(1) > 0); go_, kn_ = torch.zeros(M * n, device=c.device), torch.ones(M * n, device=c.device); f = s.flat(st).view(M * n, -1) if new.any() else None; out = f.clone() if f is not None else None; face = s.picture(look).view(M * n, -1)
        for ix in new.nonzero()[:, 0].split(32) if f is not None else ():
            N_, PN, T, P, qx = s.N[ix], s.PN[ix], s.T[ix], s.P[ix], q[ix]; firm = (s.at[ix].sum(1) > 0).float() * (1 - (-s.stay[ix] / s.firm).exp()); lay(N_, PN, s.at[ix], s.name[ix], firm); lay(T, P, s.name[ix], s.held[ix], firm)      # leave
            v = torch.bmm(N_, qx[:, :, None]); t = torch.sign(v) / D ** .5; within = lambda t: t - torch.bmm(P, t) / P0      # enter: the name that comes up, and the part of it that lies among the names given so far
            for _ in range(3): t = torch.sign(within(t)) / D ** .5
            one = (t * within(t)).sum((1, 2)); said = torch.bmm(T, t)[:, :, 0]; sp = said[:, s.V:]; like = (sp * face[ix]).sum(1) / sp.norm(dim=1).clamp(min=.3); kn = hill(like, .5, 6) * hill(one, .85, 20); seen = torch.minimum(qx, 2 * s.just.view(M * n, w)[ix]).sum(-1) / qx.sum(-1); go = kn * (1 - seen).clamp(0, 1); go = go * (go >= (s.doubt.reshape(-1)[ix] if torch.is_tensor(s.doubt) else s.doubt)); go_[ix], kn_[ix] = go, kn
            on_ = 1. if on is None else (on.expand(M, n, s.V).reshape(M * n, s.V)[ix] if on.dim() == 3 else on); out[ix] = f[ix] + go[:, None] * s.live * on_ * (said[:, :s.V] - f[ix])
            if not dry: s.N[ix], s.PN[ix], s.T[ix], s.P[ix] = N_, PN, T, P; s.at[ix], s.face[ix], s.stay[ix] = qx, face[ix], 0.; keeps = (like > s.alike) & (one > .95) & ((v * t).sum((1, 2)) > s.whole); s.name[ix] = torch.where(keeps[:, None], t[:, :, 0], (torch.randint(0, 2, (len(ix), D), generator=s.g).float() * 2 - 1).to(c.device) / D ** .5)
        if f is not None: st = s.back(out.view(M, n, -1), st)
        if not dry: s.just = torch.maximum(s.fade * s.just, c); s.stay = s.stay + 1.; s.go, s.known = go_.view(M, n), kn_.view(M, n)
        s.last = go_.view(M, n), kn_.view(M, n); return st
    def keep(s, st): s.held = torch.cat([s.flat(st).view(-1, s.V), s.face], 1)
    def look_only(s, st, look, on=None): return s.enter(st, look, on, True)
    PARTS = ('N', 'PN', 'T', 'P', 'at', 'name', 'stay', 'face', 'held', 'just', 'go', 'known')
    def state(s): return {k: getattr(s, k).clone() for k in s.PARTS}      # what must be kept when a life is put away and gone on with
    def load(s, d): [setattr(s, k, v.clone().to(s.T.device)) for k, v in d.items()]
    def numbers(s): return sum(getattr(s, k)[0].numel() for k in ('N', 'PN', 'T', 'P', 'at', 'name', 'face', 'held')) + s.at.shape[1] + 3      # how big it is, for one child, for ever
