"""A place that calls back what was held there (12-30 05:45, seat na ; fifth make 07:25, after the breaks of 가 and of the life seat ; the fourth is kept as scene_0700.py).   No slots, no list, no counting of rooms, nobody says which room it is, nothing is learnt by pushing: one table of fixed size, everything laid over everything.   An organ given by us (born with it, as people and rats are born with the maps of the hippocampus).
   What is seen now (the things in view, in no order) is written in a wide sparse code: half the cells answer to TWO things seen together, half to the whole company of three (each cell to a company of its own, two or three in a hundred at a time: pattern separation, as in the dentate gyrus).  Until the fourth make a cell answered to one thing: rooms made of the same few things could not be told apart (가, 06:56).
   leave   when the view changes, the fast memory as it last stood is laid under the code of the view that is gone (the hippocampus answers at the border of an event: Ben-Yakov & Henson 2018): only what the table did not already say, only along that part of the code which no other place has used (P, how much of every direction is still unused), and only as firmly as he stayed there (a view of one look leaves next to nothing)
   enter   the new view asks the table for the fast memory that was held here.  It is taken back in so far as (a) the place is known and (b) it was not in view just now.  A place never seen calls nothing back, and the fast memory goes on as it is.
   known   the table also holds what the place LOOKED like (PIC cells, each for one thing).  A place is known in so far as the picture that comes back points to what is seen now; to a steep power, so that two things of three of ONE place are enough: a home where one thing has been changed or has gone is still home (the life seat, 07:00).  What comes back is as long as the picture that came back with it: it is brought to full length.
           So a strange room that holds two of three things of a known one is taken for that room, changed: from the sight alone nobody could tell.  It costs the first looks there; what he then learns there is laid under the strange room's own code, never over the other's.
   (the idea that a small code brings back the whole pattern: Teyler & DiScenna 1986; that a thing met again brings back the state of mind it was met in: Howard & Kahana 2002; eleven rooms, eleven maps over the same cells: Alme et al. 2014; none of these looked up again tonight)
   Without a brain (company7_np.py; what comes back is like what was held, times how far it is called back): places of things of their own, seen again exactly .98 (12, 50 and 200 places), each thing a little otherwise (cosine .97) .95 / .93 / .83, one of three changed .5 / .27 / .08, one gone .8 / .57 / .21 ; made of few things (12 places of 6 things, 200 of 20) again .98 .98 ; never seen: things all new .02 .05 .07, one thing of a known place .1, the same few things .96"""
import torch, math, itertools
P0, SAME = 100., .6
unit = lambda x: x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
class Cells:      # every cell has a random look of its own for each thing of a company of k, answers to the product of the likenesses, in every order ; few: how many answer at a time
    def __init__(s, k, n, few, g, dev, centre=False):
        s.k = k; s.R = [unit(torch.randn(n, 8, generator=g)) for _ in range(k)]; s.th = s.m = 0.; ref = unit(torch.randn(5000, 3, 8, generator=g)); r = s.raw(ref).flatten(0, 1); s.th = r.kthvalue(int(len(r) * (1 - few)), 0).values; h = s.on(ref); s.m = h.mean(0) if centre else 0.; s.size = float(h.norm(dim=-1).mean()); s.R = [x.to(dev) for x in s.R]; s.th = s.th.to(dev); s.m = s.m.to(dev) if centre else 0.
    def raw(s, L):      # .. K 8 -> .. orders cells
        d = [L @ R.T for R in s.R]; K = L.shape[-2]
        if s.k == 1: return d[0]
        return torch.stack([math.prod(d[j][..., a, :] for j, a in enumerate(o)) for o in itertools.permutations(range(K), s.k)], -2)
    def on(s, L): return (s.raw(L) - s.th).clamp(min=0).sum(-2)
class Scene:
    def __init__(s, st, skip, wide=512, few=(.02, .03), fade=.9, sharp=None, seed=5, pic=64, tune=.05, half=.5, firm=8.):      # st: the fast memory, a tuple of M n ...; skip: (j, a, b) numbers that are of this very moment (what was just felt or heard) and are not laid down
        M, n = st[0].shape[:2]; dev = st[0].device; g = torch.Generator().manual_seed(seed); few = few if isinstance(few, tuple) else (.02, .03); s.two, s.all, s.one = Cells(2, wide // 2, few[0], g, dev), Cells(3, wide - wide // 2, few[1], g, dev), Cells(1, pic, tune, g, dev, True); s.fade, s.pic, s.sharp, s.half, s.firm = fade, pic, sharp or 6., half, firm
        s.shape = [x.shape[2:] for x in st]; s.size = [math.prod(z) for z in s.shape]; V = sum(s.size); s.live = torch.ones(V, dtype=torch.bool, device=dev); o = 0
        for j, z in enumerate(s.size):
            if skip.get(j) == 'all': s.live[o:o + z] = False
            elif j in skip: a, b = skip[j]; s.live[o + a:o + b] = False
            o += z
        z = lambda *k: torch.zeros(*k, device=dev); s.V = V; s.T = z(M * n, V + pic, wide); s.face = z(M * n, pic); s.P = (torch.eye(wide, device=dev) * P0).repeat(M * n, 1, 1); s.just = z(M, n, wide); s.at = z(M * n, wide); s.stay = z(M * n); s.held = z(M * n, V + pic); s.lot = None; s.g = torch.Generator().manual_seed(seed + 1); s.go = z(M, n); s.known = z(M, n)      # the table | what is still unused | what was in view just now | the view he stands before, how long already, and the fast memory as it last stood there
    def flat(s, st): return torch.cat([x.flatten(2) for x in st], -1).float()
    def back(s, f, st): return tuple(x.reshape(*y.shape).to(y.dtype) for x, y in zip(f.split(s.size, -1), st))
    def seen_as(s, look): return look.float() / (look.float().square().sum(-1, keepdim=True) + .01).sqrt()
    def code(s, look): x = s.seen_as(look); return unit(torch.cat([s.two.on(x) / s.two.size, s.all.on(x) / s.all.size], -1))      # look M n K 8
    def picture(s, look): return unit(s.one.on(s.seen_as(look)) - s.one.m)      # what the view looks like, in no order: M n PIC
    def enter(s, st, look, on=None):      # on: M n V, which numbers may be called back (for tests)
        c = s.code(look); M, n, w = c.shape
        if s.lot is not None:      # the mindless twin: whenever the view changes, another address drawn by lot (as many writings, as many callings back, at the same doors)
            if not hasattr(s, 'way'): s.way = torch.arange(w, device=c.device).repeat(M * n, 1); s.saw = torch.zeros(M * n, w, device=c.device)
            t_ = c.reshape(M * n, w); ch = ((t_ * s.saw).sum(1) < SAME) & (t_.sum(1) > 0); s.way = torch.where(ch[:, None], torch.rand(M * n, w, generator=s.g).argsort(1).to(c.device), s.way); s.saw = torch.where(ch[:, None], t_, s.saw); c = torch.where(s.lot, t_.gather(1, s.way).view(M, n, w), c)
        q = c.reshape(M * n, w); new = ((q * s.at).sum(1) < SAME) & (q.sum(1) > 0); s.go = torch.zeros(M * n, device=c.device); s.known = torch.ones(M * n, device=c.device); f = s.flat(st) if new.any() else None; seen_ = f.view(M * n, -1).clone() if f is not None else None; face = s.picture(look).view(M * n, -1)
        for ix in new.nonzero()[:, 0].split(32) if f is not None else ():
            T, P, old, qx = s.T[ix], s.P[ix], s.at[ix][:, :, None], q[ix][:, :, None]; had = ((old.sum((1, 2)) > 0).float() * (1 - (-s.stay[ix] / s.firm).exp()))[:, None, None]
            Pc = torch.bmm(P, old); l = torch.bmm(old.mT, Pc).clamp(min=1e-6); T.baddbmm_(s.held[ix][:, :, None] - torch.bmm(T, old), (Pc / l * had * l.clamp(max=1)).mT); P.baddbmm_(Pc * ((l - 1).clamp(min=0) / l ** 2) * had, Pc.mT, alpha=-1.); s.T[ix], s.P[ix] = T, P      # leave: afterwards this view is known (one part in P0 is left open, however often he has been here: no counting of visits)
            said = torch.bmm(T, qx)[:, :, 0]; sp = said[:, s.V:]; long = sp.norm(dim=1); kn = ((sp * face[ix]).sum(1) / long.clamp(min=1e-6)).clamp(0, 1) ** s.sharp; kn = kn / (kn + s.half ** s.sharp); seen = torch.minimum(q[ix], 2 * s.just.view(M * n, w)[ix]).sum(-1) / q[ix].sum(-1); go = kn * (1 - seen).clamp(0, 1); s.go[ix], s.known[ix] = go, kn
            said = said[:, :s.V] / long.clamp(min=.25)[:, None]; fx = f.view(M * n, -1)[ix]; on_ = 1. if on is None else (on.expand(M, n, s.V).reshape(M * n, s.V)[ix] if on.dim() == 3 else on); seen_[ix] = fx + go[:, None] * s.live * on_ * (said - fx); s.at[ix] = q[ix]; s.face[ix] = face[ix]; s.stay[ix] = 0.      # enter
        if f is not None: st = s.back(seen_.view(M, n, -1), st)
        s.just = torch.maximum(s.fade * s.just, c); s.stay = s.stay + 1.; s.go, s.known = s.go.view(M, n), s.known.view(M, n); return st
    def keep(s, st): s.held = torch.cat([s.flat(st).view(-1, s.V), s.face], 1)
    def look_only(s, st, look, on=None):      # as enter, but leaves no trace (for a question put to a twin)
        k_ = s.PARTS + (('way', 'saw') if hasattr(s, 'way') else ()); old = [getattr(s, k).clone() for k in k_]; g_ = s.g.get_state(); out = s.enter(st, look, on); [setattr(s, k, v) for k, v in zip(k_, old)]; s.g.set_state(g_); return out
    PARTS = ('T', 'P', 'just', 'at', 'stay', 'held', 'go', 'known', 'face')
    def state(s): return {k: getattr(s, k).clone() for k in s.PARTS}      # what must be kept when a life is put away and gone on with
    def load(s, d): [setattr(s, k, v.clone().to(s.T.device)) for k, v in d.items()]
    def numbers(s): return s.T.shape[1] * s.T.shape[2] + s.P.shape[1] ** 2 + 2 * s.P.shape[1] + s.V + 2 * s.pic + 1      # how big it is, for one child, for ever
