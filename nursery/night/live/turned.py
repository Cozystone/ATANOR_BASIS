"""The turned rule: learn the new without shaking the old (12-30 03:50, seat of memory, walls 1 and 6).
Why the old is lost: in forty copies that really lived a day without the old rooms (f1, h1), what was lost goes .92 with half the mean of (push of an old room . way made)^2, the WHOLE Fisher of childhood; its diagonal is some hundred times smaller.
The harm is many links going the same way at once, along a few directions in which the old rooms themselves push hard.  A rule that looks at links one by one cannot see it.
What is kept from childhood, once: for every matrix the axes of its rows and of its columns along which the old rooms push, and how hard they push along each pair of them.  Its size does not grow with what is lived.  No old room is lived again.
What is done: every push is seen along these axes, divided by how hard childhood pushes there, and turned back.  Its rate is told as the rate of Adam that would learn as fast to the first order.
Family: EKFAC (George et al. 2018) as the measure of Natural Continual Learning (Kao et al. 2021), online Laplace (Ritter et al. 2018) for the evenings; not a new rule.
   T = Turned(E, n, one, who)      n rooms a copy; one(j) -> the pushes of the j-th room of every copy (copies x links); who: which brain every copy was born with (copies of one brain measure together)
   T.step(th, d, rate, count)      d raw pushes, rate (copies x 1, nought where the rule is not wanted), count: whether these minutes have not been counted before
   T.step(.., now)             now (copies, bool): the rate is also as high as the pushes of the last hour or two agree with one another (steady share over RHO0, at most TOP): quick when there is something to learn, still when there is nothing.  Family: vSGD (Schaul, Zhang, LeCun 2013), one number for the whole brain
   T.evening(which, weight)        the day is added to what is to be kept, as weight kinds of childhood out of 16, for the copies in which (bool); the axes are found anew; the size stays
   T.state() / T.back(state)       all it has to carry when the child is put off and on again (27 MB a brain); without it every evening is forgotten
12-30 05:45, after the reader's findings (walls/checks/rule.json): a link that childhood never pushed is FREE (the greatest weight), so that a new organ learns from its first day ; until then it had the weight nought and stood still (free=False: as it was ; night/strict keeps its own copy).  The evening adds the day to links that are not part of a matrix too (biases, single rows)."""
import torch
class Turned:
    @torch.no_grad()
    def __init__(s, E, n, one, who, damp=.01, long=.3, keep=.99, rho0=.1, top=2., free=True):
        w_ = torch.tensor(who, device=E.DEV); s.M = M = len(who); B = int(w_.max()) + 1; s.damp, s.long, s.keep, s.rho0, s.top = damp, long, keep, rho0, top; s.A = s.D = None; s.at = [(a, b, tuple(z)) for k, (a, b, z) in E.OFF.items() if len(z) == 2 and min(z) > 1]; Z = lambda i: [torch.zeros(M, z[i], z[i], device=E.DEV) for a, b, z in s.at]; s.CL, s.CR, s.DL, s.DR = Z(0), Z(1), Z(0), Z(1); s.nd = 0; s.free = free; s.single(max(b for a, b, z in E.OFF.values()), E.DEV)
        same = lambda x: (torch.zeros(B, *x.shape[1:], device=x.device).index_add_(0, w_, x) / torch.bincount(w_, minlength=B).view(-1, *[1] * (x.dim() - 1)))[w_]; used = 0.
        for j in range(n): g = one(j); s.outer(g, s.CL, s.CR); used = used + g ** 2
        s.CL, s.CR = [same(x) / n for x in s.CL], [same(x) / n for x in s.CR]; s.L, s.R = s.axes(s.CL), s.axes(s.CR); F = 0.
        for j in range(n): F = F + s.turn(one(j)) ** 2
        s.F = same(F) / n; s.used = torch.ones_like(s.F) if free else (same(used) > 0).float(); s.weigh(); s.m = torch.zeros_like(s.F); s.v, s.tm, s.w = s.m.clone(), s.m.clone(), 0.
    axes = staticmethod(lambda C: [torch.linalg.eigh(x.double())[1].float() for x in C])
    size = property(lambda s: sum(z[0] ** 2 + z[1] ** 2 for a, b, z in s.at) + s.F.shape[1])      # numbers kept for one brain
    def single(s, size, dev): o = torch.ones(size, dtype=torch.bool); [o.__setitem__(slice(a, b), False) for a, b, z in s.at]; s.ix = o.nonzero()[:, 0].to(dev); s.DV = torch.zeros(s.M, len(s.ix), device=dev)      # the links that are not part of a matrix
    def take(s, d): s.outer(d, s.DL, s.DR); s.DV += d[:, s.ix] ** 2; s.nd += 1      # one push of the day
    KEEP = 'CL CR DL DR L R F W used m v tm w A D DV nd'.split()
    def state(s): return {k: getattr(s, k) for k in s.KEEP}
    def back(s, x): [setattr(s, k, v) for k, v in x.items()]
    def deal(s, ix):      # the measure of copy ix[m] of those it was measured with goes to copy m
        i = torch.tensor(ix, device=s.F.device); s.M = len(ix); f = lambda v: [x[i].clone() for x in v] if isinstance(v, list) else v[i].clone() if torch.is_tensor(v) else v; s.back({k: f(v) for k, v in s.state().items()}); return s
    def weigh(s): s.W = (1. if s.free else s.F > 0) / (s.F + s.damp * s.F.sum(1, keepdim=True) / (s.F > 0).sum(1, keepdim=True).clamp(min=1) + 1e-30)
    def outer(s, g, L, R):
        for i, (a, b, z) in enumerate(s.at): w = g[:, a:b].reshape(s.M, *z); L[i] += torch.bmm(w, w.transpose(1, 2)); R[i] += torch.bmm(w.transpose(1, 2), w)
    def turn(s, g, back=False):      # copies x links: every matrix seen along the axes (or back from there)
        o = g.clone()
        for (a, b, z), l, r in zip(s.at, s.L, s.R): w = g[:, a:b].reshape(s.M, *z); o[:, a:b] = (torch.bmm(torch.bmm(l, w), r.transpose(1, 2)) if back else torch.bmm(torch.bmm(l.transpose(1, 2), w), r)).reshape(s.M, b - a)
        return o
    @torch.no_grad()
    def step(s, th, d, rate, count=True, now=None, floor=None):      # floor (links): the step is never divided by less than this mean squared push (the lead's +news)
        d = torch.where(d.square().sum(1, keepdim=True).isfinite(), d, torch.zeros_like(d)); d = d * (20. / (d.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); t = s.turn(d)
        if now is not None and s.D is not None: rate = rate * torch.where(now.view(-1, 1), (s.A / s.D / s.rho0).clamp(min=0, max=s.top), torch.ones_like(s.A))
        if s.w: v_ = (s.v / s.w).clamp(min=1e-12); quick = ((s.m / s.w) ** 2 / (v_ if floor is None else torch.maximum(v_, floor)).sqrt() * s.used).sum(1, keepdim=True) / (s.W * (s.tm / s.w) ** 2).sum(1, keepdim=True).clamp(min=1e-30); way = s.turn(s.W * t, True) * quick * rate; th -= way * (s.long / way.norm(dim=1, keepdim=True).clamp(min=1e-12)).clamp(max=1.)
        if count and s.w:
            a, b = (s.W * t * s.tm).sum(1, keepdim=True) / s.w, (s.W * t * t).sum(1, keepdim=True); s.A, s.D = (a, b) if s.D is None else (.95 * s.A + .05 * a, .95 * s.D + .05 * b)
        if count: c = 1 - s.keep; s.m.lerp_(d, c); s.v.lerp_(d * d, c); s.tm.lerp_(t, c); s.w = s.keep * s.w + c; s.take(d)
    @torch.no_grad()
    def evening(s, which, weight=1., rooms=4):      # a push of the day is the mean of about `rooms` rooms
        if s.nd == 0: return
        q = which.to(s.F.device).float().view(-1, 1, 1); tr = lambda x: x.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-30)
        for i, (a, b, z) in enumerate(s.at):
            dl, dr = s.DL[i] * rooms / s.nd, s.DR[i] * rooms / s.nd; l0, r0 = s.L[i], s.R[i]; s.CL[i] = s.CL[i] + q * weight / 16 * dl; s.CR[i] = s.CR[i] + q * weight / 16 * dr; l, r = (torch.where(q > 0, torch.linalg.eigh(c.double())[1].float(), o) for c, o in ((s.CL[i], l0), (s.CR[i], r0)))
            f = torch.bmm(torch.bmm(torch.bmm(l.transpose(1, 2), l0) ** 2, s.F[:, a:b].reshape(s.M, *z)), torch.bmm(r0.transpose(1, 2), r) ** 2); el, er = torch.bmm(l.transpose(1, 2), torch.bmm(dl, l)).diagonal(dim1=1, dim2=2), torch.bmm(r.transpose(1, 2), torch.bmm(dr, r)).diagonal(dim1=1, dim2=2); f = f + q * weight / 16 * el[:, :, None] * er[:, None, :] / tr(dl)[:, None, None]; s.F[:, a:b] = torch.where(q > 0, f, s.F[:, a:b].reshape(s.M, *z)).reshape(s.M, b - a); s.L[i], s.R[i] = l, r; s.DL[i].zero_(); s.DR[i].zero_()
        s.F[:, s.ix] += which.to(s.F.device).float()[:, None] * weight / 16 * s.DV * rooms / s.nd; s.DV.zero_(); s.nd = 0; s.weigh(); s.tm.zero_(); s.m.zero_(); s.v.zero_(); s.w = 0.      # the means were kept along the old axes: they are gathered anew
