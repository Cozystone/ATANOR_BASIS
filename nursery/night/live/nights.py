"""The night, walked so that the old is not shaken (12-30 04:45, seat of memory).  The law of the night is ga's (walls/w3/keep_home.py): asleep, the links learn to do with an EMPTY memory what was done by day with a full one.  The way of walking is turned.py's: childhood's measure decides where a step is short.
WHAT IS DREAMT IS NOT DECIDED HERE.  The caller hands over dream(k), asked once for every step k, which gives
   X      copies x looks x dreams x 51    what is seen, heard and felt at each look, in the columns of the day's own record (look 24, sound 8, belly, lamp, felt 17)
   want   copies x looks x dreams x 4     the chances of the four acts that are to be done there
   (on    copies x looks x dreams         at which looks it is asked; may be left out: at all)
Every dream begins with nothing in mind.  One look long and nothing felt is ga's first form; longer dreams, scenes nobody lived, anything else is the caller's.
   night(J, OP, named, th, T, dream, steps, rate)     th (copies x links) is changed in place; T: a turned.Turned (or whatever has turn, W, used), T is not changed by the night; rate is told as the rate of Adam that would learn as fast to the first order; which (copies, bool): who sleeps
        walk: a Walk(T) kept by the caller from night to night (as in the nights that were read); left out: every night begins anew
        -> how far the empty mind was from what is wanted, at the first and at the last step, copy by copy (nats a look)
Makers of dreams, for whoever wants them (none knows anything of any room):
   two_looks(before, X, chances, n, g)   as of_the_day, but what was just felt is in it, and the look before comes first
   of_the_day(X, chances, n, g)       moments drawn by lot from what was lived: X looks x copies x 51, chances looks x copies x 4 (the leaning she really had).  felt=False, heard=False: nothing felt, nothing heard, as in ga's first form
   as_i_am_now(J, OP, p, st, scenes)  scenes(k) gives X; what she would do there now, with the memory she has now, is what the empty mind is to learn (ga's LAW=bed: nothing of the day need be kept; it missed the line in a world that changes, 04:33)
What was learnt tonight can be kept against the nights to come (asked for by ga, 04:50):
   hold(J, OP, named, th, T, dream, moments, weight)     when the night is over, the empty mind is shown moments of the same dreams once more ; for each, one act is drawn from what it would do NOW, and the way in which that act's chance leans on the links is added to T's measure, as weight kinds of childhood out of sixteen (64 looks to a room).  Not the pushes of the night itself: those go to nought as it learns, and nought would keep nothing.  The axes are found anew ; their size stays.  Changes T (call it after T.evening, never before)
   own(file, at, copies)       a turned.Turned made from an axes file (axes.py), one measure for every copy, for programs that run without the card ; at: [(first, last, shape)] of every matrix, in the order of the links
Family: complementary learning systems (McClelland 1995), context distillation (Snell 2022); the measure: EKFAC in Natural Continual Learning (Kao 2021); hold: online EWC (Schwarz 2018), online Laplace (Ritter 2018).  Not a new rule."""
import torch
class Walk:      # Adam's pace and momentum, childhood's measure; means of its own, so that the day's are left as they were
    def __init__(s, T, b1=.9, b2=.999): s.T, s.b1, s.b2, s.n, s.m, s.v = T, b1, b2, 0, 0., 0.
    @torch.no_grad()
    def step(s, th, d, rate):
        T = s.T; d = torch.where(d.square().sum(1, keepdim=True).isfinite(), d, torch.zeros_like(d)) * T.used; s.n += 1; s.m = s.b1 * s.m + (1 - s.b1) * d; s.v = s.b2 * s.v + (1 - s.b2) * d * d; m, v = s.m / (1 - s.b1 ** s.n), s.v / (1 - s.b2 ** s.n); t = T.turn(m)
        quick = (m * m / (v.sqrt() + 1e-8)).sum(1, keepdim=True) / (T.W * t * t).sum(1, keepdim=True).clamp(min=1e-30); th -= rate * quick * T.turn(T.W * t, True) * T.used
def beats(J, OP, p, X, st):      # looks of many dreams, one after another -> copies x looks x dreams x 4 leanings
    M, L, n, _ = X.shape; out = []
    for t in range(L): x = X[:, t]; lg, _, _, st = J.beat(p, x[..., :24].reshape(M, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], st, OP); out.append(lg.reshape(M, n, -1))
    return torch.stack(out, 1)
def night(J, OP, named, th, T, dream, steps=60, rate=3e-4, which=None, walk=None, still=None):      # still (copies x links, bool): links that are not to be moved by the night
    w = walk or Walk(T); far = []; keep = None if which is None else which.to(th.device).view(-1, 1); rate = torch.as_tensor(rate, dtype=th.dtype, device=th.device).view(-1, 1) if not torch.is_tensor(rate) else rate.to(th).view(-1, 1)
    for k in range(steps):
        X, want, *on = dream(k); X, want = X.to(th), want.to(th); on = on[0].to(th) if on else torch.ones_like(want[..., 0]); size = on.sum((1, 2)).clamp(min=1)
        with torch.enable_grad(): leaf = th.detach().clone().requires_grad_(); lg = beats(J, OP, named(leaf), X, J.fresh(X.shape[0], X.shape[2], opts=OP)); miss = (-(want * lg.log_softmax(3)).sum(3) * on).sum((1, 2)) / size; d, = torch.autograd.grad(miss.sum(), leaf); d = d if still is None else d.masked_fill(still, 0.)
        far.append((miss.detach() + ((want * want.clamp(min=1e-9).log()).sum(3) * on).sum((1, 2)) / size).cpu()); w.step(th, d, rate if keep is None else rate * keep)
    return far[0], far[-1]
def of_the_day(X, chances, n=32, g=None, felt=False, heard=False):
    L, M = X.shape[:2]; i = torch.arange(M, device=X.device)
    def dream(k):
        q = torch.randint(0, L, (n, M), generator=g, device=g.device if g is not None else X.device).to(X.device); x = X[q, i[None]].transpose(0, 1).clone()
        if not felt: x[..., 34:51] = 0.
        if not heard: x[..., 24:32] = 0.
        return x[:, None], chances[q, i[None]].transpose(0, 1)[:, None]
    return dream
def two_looks(before, X, chances, n=32, g=None, heard=False):      # (12-30 07:45, asked for by the seat of life: a home whose food goes in an order, "red gave nothing, so now yellow") dreams of two looks: the look before as it was seen, nothing felt, nothing asked ; then the look itself, with what was just felt, and that one is asked.  With the feeling alone, one look long, the empty mind would have touched something it never saw, which no waking life has.   before, X: moments x copies x 51, the look before every moment and the moment ; chances: moments x copies x 4
    P, M = X.shape[:2]; i = torch.arange(M, device=X.device)
    def dream(k):
        q = torch.randint(0, P, (n, M), generator=g, device=g.device if g is not None else X.device).to(X.device); x = torch.stack([before[q, i[None]], X[q, i[None]]]).permute(2, 0, 1, 3).clone(); x[:, 0, :, 34:51] = 0.      # copies x 2 x n x 51
        if not heard: x[..., 24:32] = 0.
        w = chances[q, i[None]].transpose(0, 1); on = torch.zeros(M, 2, n, device=X.device); on[:, 1] = 1.; return x, torch.stack([torch.full_like(w, .25), w], 1), on
    return dream
def as_i_am_now(J, OP, p, st, scenes):
    @torch.no_grad()
    def dream(k): X = scenes(k); n = X.shape[2]; return X, beats(J, OP, p, X, tuple(x.expand(x.shape[0], n, *x.shape[2:]) for x in st)).softmax(3)
    return dream
def hold(J, OP, named, th, T, dream, moments=128, weight=1., which=None, g=None):
    assert T.nd == 0, 'close the day first (T.evening): what the day gathered must not be mixed with what the night knows'; k = j = 0
    while j < moments:
        X, _, *on = dream(k); k += 1; X = X.to(th); on = on[0].to(th) if on else torch.ones(X.shape[:3], device=th.device, dtype=th.dtype)
        for i in range(min(X.shape[2], moments - j)):      # one dream at a time: only so is it known how each leans on the links
            with torch.enable_grad(): leaf = th.detach().clone().requires_grad_(); lg = beats(J, OP, named(leaf), X[:, :, i:i + 1], J.fresh(X.shape[0], 1, opts=OP))[:, :, 0].log_softmax(2); a = torch.multinomial(lg.detach().exp().flatten(0, 1).to(g.device if g is not None else th.device), 1, generator=g).to(th.device).view(*lg.shape[:2], 1); d, = torch.autograd.grad((lg.gather(2, a)[..., 0] * on[:, :, i]).sum(), leaf)
            T.take(d); j += 1
    T.evening(torch.ones(T.M, dtype=torch.bool) if which is None else which, weight, rooms=1 / 64)
@torch.no_grad()
def own(file, at, copies, damp=.01, dev='cpu', free=True):
    import turned; A = torch.load(file, map_location=dev); T = turned.Turned.__new__(turned.Turned); T.M, T.damp, T.long, T.keep, T.rho0, T.top, T.A, T.D, T.nd = copies, damp, .3, .99, .1, 2., None, None, 0; T.at = [(a, b, tuple(z)) for k, a, b, z in at if k in A['U']]; U = [A['U'][k] for k, a, b, z in at if k in A['U']]; big = lambda x: x[None].expand(copies, *x.shape).clone()
    T.L, T.R = [big(l) for l, r in U], [big(r) for l, r in U]; T.free = free; T.F = big(A['FT']); T.used = torch.ones_like(T.F) if free else big((A['F'] > 0).float()); T.single(T.F.shape[1], dev); f = [A['FT'][a:b].reshape(z) for a, b, z in T.at]; T.CL, T.CR = [big(l * x.sum(1) @ l.T) for x, (l, r) in zip(f, U)], [big(r * x.sum(0) @ r.T) for x, (l, r) in zip(f, U)]; T.DL, T.DR = [torch.zeros_like(x) for x in T.CL], [torch.zeros_like(x) for x in T.CR]; T.weigh(); T.m = torch.zeros_like(T.F); T.v, T.tm, T.w = T.m.clone(), T.m.clone(), 0.; return T
