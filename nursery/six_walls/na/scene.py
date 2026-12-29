"""A place that calls back what was held there (12-30 05:45, third make 06:02, fourth 07:00, seat na).   No slots, no list, no counting of rooms, nobody says which room it is, nothing is learnt by pushing: one table of fixed size, everything laid over everything.   An organ given by us (born with it, as people and rats are born with the maps of the hippocampus).
   What is seen now (the things in view, in no order) is written in a wide sparse code (each of WIDE cells answers to a look of its own, one in fifty at a time: pattern separation, as in the dentate gyrus).  Rooms with other things lie nearly at right angles.
   leave   when the view changes, the fast memory as it last stood is laid under the code of the view that is gone (the hippocampus answers at the border of an event: Ben-Yakov & Henson 2018): only what the table did not already say, and only along that part of the code which no other place has used (P, one matrix WIDE x WIDE: how much of every direction is still unused)
   enter   the new view asks the table for the fast memory that was held here.  It is taken back in so far as (a) the view lies inside what has been seen before and (b) it was not in view just now: walking into a known place.  A place never seen calls nothing back, and the fast memory goes on as it is.
   (the idea that a small code brings back the whole pattern: Teyler & DiScenna 1986; that a thing met again brings back the state of mind it was met in: Howard & Kahana 2002; eleven rooms, eleven maps over the same cells: Alme et al. 2014; none of these looked up again tonight)
   How a known place is told from a new one (fourth make): the table also holds what the place LOOKED like, a second picture of the view (PIC cells tuned otherwise); a place is known in so far as the picture that comes back is the one that is seen now (how much of it comes back times how well it points the same way).  The third make asked how much of the view lies inside what has been seen: in a table that has taken in two hundred places everything looks known then (never seen .81, four hundred .98), and a long life would have called up false memories in every new room (known_np.py, known2_np.py)
   Without a brain (places2_np.py): 256 cells hold 12 places at 1.00 and 50 at .98, 200 at .80; the first make (a plain delta rule, 'known' as a sum) held 50 at .7 and took every new place for a known one."""
import torch, math
P0, SAME = 100., .9
class Scene:
    def __init__(s, st, skip, wide=256, few=.02, fade=.9, sharp=None, seed=5, pic=64, tune=.03):      # st: the fast memory, a tuple of M n ...; skip: (j, a, b) numbers that are of this very moment (what was just felt or heard) and are not laid down
        M, n = st[0].shape[:2]; dev = st[0].device; g = torch.Generator().manual_seed(seed); u = lambda x: x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        s.R = u(torch.randn(wide, 8, generator=g)); s.th = float((u(torch.randn(20000, 8, generator=g)) @ s.R.T).flatten()[:2000000].quantile(1 - few)); s.R = s.R.to(dev); s.fade, s.pic = fade, pic; s.sharp = sharp if sharp is not None else 2. if pic else 4.
        if pic: q_ = u(torch.randn(20000, 8, generator=g)); s.Rp = u(torch.randn(pic, 8, generator=g)); s.tp = float((q_ @ s.Rp.T).flatten()[:2000000].quantile(1 - tune)); s.mp = ((q_ @ s.Rp.T - s.tp).clamp(min=0).mean(0)).to(dev); s.Rp = s.Rp.to(dev)
        s.shape = [x.shape[2:] for x in st]; s.size = [math.prod(z) for z in s.shape]; V = sum(s.size); s.live = torch.ones(V, dtype=torch.bool, device=dev); o = 0
        for j, z in enumerate(s.size):
            if skip.get(j) == 'all': s.live[o:o + z] = False
            elif j in skip: a, b = skip[j]; s.live[o + a:o + b] = False
            o += z
        z = lambda *k: torch.zeros(*k, device=dev); s.V = V; s.T = z(M * n, V + pic, wide); s.face = z(M * n, pic); s.P = (torch.eye(wide, device=dev) * P0).repeat(M * n, 1, 1); s.just = z(M, n, wide); s.at = z(M * n, wide); s.held = z(M * n, V); s.lot = None; s.g = torch.Generator().manual_seed(seed + 1); s.go = z(M, n); s.known = z(M, n)      # the table | what is still unused | what was in view just now | the view he stands before, and the fast memory as it last stood there
    def flat(s, st): return torch.cat([x.flatten(2) for x in st], -1).float()
    def back(s, f, st): return tuple(x.reshape(*y.shape).to(y.dtype) for x, y in zip(f.split(s.size, -1), st))
    def code(s, look): h = (look @ s.R.T - s.th).clamp(min=0).sum(-2); return h / h.norm(dim=-1, keepdim=True).clamp(min=1e-6)      # look M n K 8
    def picture(s, look): h = ((look @ s.Rp.T - s.tp).clamp(min=0) - s.mp).sum(-2); return h / h.norm(dim=-1, keepdim=True).clamp(min=1e-6)      # what the view looks like, in no order: M n PIC
    def enter(s, st, look, on=None):      # on: M n V, which numbers may be called back (for tests)
        c = s.code(look); M, n, w = c.shape
        if s.lot is not None:      # the mindless twin: whenever the view changes, another address drawn by lot (as many writings, as many callings back, at the same doors)
            if not hasattr(s, 'way'): s.way = torch.arange(w, device=c.device).repeat(M * n, 1); s.saw = torch.zeros(M * n, w, device=c.device)
            t_ = c.reshape(M * n, w); ch = ((t_ * s.saw).sum(1) < SAME) & (t_.sum(1) > 0); s.way = torch.where(ch[:, None], torch.rand(M * n, w, generator=s.g).argsort(1).to(c.device), s.way); s.saw = torch.where(ch[:, None], t_, s.saw); c = torch.where(s.lot, t_.gather(1, s.way).view(M, n, w), c)
        q = c.reshape(M * n, w); new = ((q * s.at).sum(1) < SAME) & (q.sum(1) > 0); s.go = torch.zeros(M * n, device=c.device); s.known = torch.ones(M * n, device=c.device); f = s.flat(st) if new.any() else None; seen_ = f.view(M * n, -1).clone() if f is not None else None; face = s.picture(look).view(M * n, -1) if s.pic else s.face; s.held = torch.cat([s.held, s.face], 1) if s.held.shape[1] == s.V else s.held
        for ix in new.nonzero()[:, 0].split(32) if f is not None else ():
            T, P, old, qx = s.T[ix], s.P[ix], s.at[ix][:, :, None], q[ix][:, :, None]; had = (old.sum((1, 2), keepdim=True) > 0).float()
            Pc = torch.bmm(P, old); l = torch.bmm(old.mT, Pc).clamp(min=1e-6); T.baddbmm_(s.held[ix][:, :, None] - torch.bmm(T, old), (Pc / l * had).mT); P.baddbmm_(Pc * ((l - 1).clamp(min=0) / l ** 2) * had, Pc.mT, alpha=-1.); s.T[ix], s.P[ix] = T, P      # leave: afterwards this view is known (one part in P0 is left open, however often he has been here: no counting of visits)
            said = torch.bmm(T, qx)[:, :, 0]; sp = said[:, s.V:]; kn = (1 - torch.bmm(qx.mT, torch.bmm(P, qx))[:, 0, 0] / P0).clamp(0, 1) if not s.pic else (sp * face[ix]).sum(1).clamp(0, 1) * ((sp * face[ix]).sum(1) / sp.norm(dim=1).clamp(min=1e-6)).clamp(0, 1); seen = torch.minimum(q[ix], 2 * s.just.view(M * n, w)[ix]).sum(-1) / q[ix].sum(-1); go = kn ** s.sharp * (1 - seen).clamp(0, 1); s.go[ix], s.known[ix] = go, kn
            said = said[:, :s.V]; fx = f.view(M * n, -1)[ix]; on_ = 1. if on is None else (on.expand(M, n, s.V).reshape(M * n, s.V)[ix] if on.dim() == 3 else on); seen_[ix] = fx + go[:, None] * s.live * on_ * (said - fx); s.at[ix] = q[ix]; s.face[ix] = face[ix]      # enter
        if f is not None: st = s.back(seen_.view(M, n, -1), st)
        s.just = torch.maximum(s.fade * s.just, c); s.go, s.known = s.go.view(M, n), s.known.view(M, n); return st
    def keep(s, st): s.held = torch.cat([s.flat(st).view(-1, s.V), s.face], 1)
    def look_only(s, st, look, on=None):      # as enter, but leaves no trace (for a question put to a twin)
        k_ = s.PARTS + (('way', 'saw') if hasattr(s, 'way') else ()); old = [getattr(s, k).clone() for k in k_]; g_ = s.g.get_state(); out = s.enter(st, look, on); [setattr(s, k, v) for k, v in zip(k_, old)]; s.g.set_state(g_); return out
    PARTS = ('T', 'P', 'just', 'at', 'held', 'go', 'known', 'face')
    def state(s): return {k: getattr(s, k).clone() for k in s.PARTS}      # what must be kept when a life is put away and gone on with
    def load(s, d): [setattr(s, k, v.clone().to(s.T.device)) for k, v in d.items()]
    def numbers(s): return s.T.shape[1] * s.T.shape[2] + s.P.shape[1] ** 2 + 2 * s.P.shape[1] + s.V + s.pic      # how big it is, for one child, for ever
