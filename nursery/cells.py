"""The new memory in a real infant (12-24 19:45). Same core, same lessons, same reading, same rearing as ears.py; only the organ underneath is new (organ25-28.py, where every part was priced on an untrained memory).
THE ORGAN (class Cells)
  cell    empty until its sheet meets a situation that wakes nobody: then the least needed cell takes that situation in whole, in one stroke. A known situation only mends what its cells say.
          It ages as much as it is awake, by the span of its sheet. Need = how often and how lately it was of use (power law).
  sheet   a random handful of the senses, a guess at what matters. Every sheet mends its own error.
  voice   multiplied by exp(-BETA error^2) at every event; ALPHA of all voice flows back to the prior.
  night   (only in lives longer than NIGHT beats, SLEEP=1) the stretches that were not foretold are re-lived by the sheets, by children of the useful ones and by new guesses, all starting empty;
          a guess gets a seat only if it lowers what is left unexplained by more than PRICE; nobody else's seat is touched but TURN a night; prior voice = the share of the stretches it explains.
QUESTION ONE, about each thing in view: what did such a situation mean?       QUESTION TWO (seeds 1301..), about each of its own acts: where will this take me?   both as in ears.py
  waking  (organ35.py, 12-24 20:50) a place left long ago wakes cells that slept for long. When at least WAKE of all answers come from cells that slept more than REST beats, the voice is dealt out anew among those who know,
          exp(-TR x mean error of the cells now awake), whatever it had been. After a night every cell has slept long. WAKE=2: without this rule (301-304 were reared so; in 64 beats nothing is left and come back to).
          REST 64 (12-24 21:40): with 16 it fired by mistake in rooms whose rule keeps turning. Kept by the throw-out exam holdout.py (+.06 to +.11 in kinds never used to choose it, no harm); the comeback rule of organ37.py was thrown out there (-.06 where the world had moved).
Inborn (given by me): how a cell takes, mends, ages, gives way; the spans; the voice rule; the night; the list of senses and their scale.   Learnt: what an experience means (the lesson), what to do with what is recalled.   Never told: which sense matters, what is good, what to try.
The organ holds no learnt weight: a life's whole recall is a fixed matrix times its lessons, q[t,j] = sum_s A[t,j,s] lesson_s. While rearing, the cells carry that matrix along instead of the lessons themselves.
   QUEUE=.. python cells.py SLOTS      python cells.py check      python cells.py time LIVES SEEDS"""
import os, sys, time, torch
import ears as Er, broad as Bd, flock as F, infant2 as I, laws as Lw
from ears import heads, whole_life
from infant2 import DEV, K, D, A, W, L
from torch.nn import functional as f_
E = lambda k, d: type(d)(os.environ.get(k, d)); MS, MA, KAP, TH, RATE, BETA, ALPHA, PG = E('MS', 24), E('MA', 16), E('KAP', 4.), E('TH', .5), E('RATE', .6), E('BETA', 1.), E('ALPHA', .01), E('PG', .5); C1, C2 = E('MC', 128), E('MC2', 64); LO, HI = [float(x) for x in os.environ.get('SPAN', '1,1024').split(',')]
SLEEP, NIGHT, GEN, KIDS, SLOTS, LEN, GATE, PRICE, TURN, A0, MUT, FRESH, KEEPB = E('SLEEP', 1), E('NIGHT', 256), E('GEN', 2), E('KIDS', 24), E('SLOTS', 16), E('LEN', 32), E('GATE', .06), E('PRICE', 1.), E('TURN', 2), E('A0', 2.), E('MUT', .15), E('FRESH', .25), E('KEEPB', .25); GROUP, STEP = E('GROUP', 2), 8; WAKE, REST, TR = E('WAKE', .4), E('REST', 64.), E('TR', 16.); PAGE = E('PAGE', 1)      # PAGE: a diary page that is full is turned (audit of 24 December; 0 = as the infants 301-304 were examined)
FE = D + 2 * A + 1; ONE, TWO = [D, K, 1, 1, W, FE], [A, 1, 1, W, FE]; Q, H = Er.Q, Er.H; E3, EYE, lin = Er.E3, F.EYE, F.lin; r2 = 2 ** .5
def picks(seed, G, m, always=None):
    g = torch.Generator().manual_seed(seed); pk = (torch.rand(m, G, generator=g) < PG).float(); pk[pk.sum(1) == 0, 0] = 1.
    if always is not None: pk[:, always] = 1.
    return pk
def spans(seed, m): return LO * (HI / LO) ** torch.rand(m, generator=torch.Generator().manual_seed(seed))
def organ(seed): s = seed % 1000; return {'PK1': picks(9500 + s, len(ONE), MS), 'PK2': picks(9700 + s, len(TWO), MA, 0), 'SPA1': spans(9600 + s, MS), 'SPA2': spans(9800 + s, MA), 'BOTH': torch.tensor([float(seed >= 1000)])}      # a sheet about acts always hears the act
def adopt(sd, seed): return {**{k: v for k, v in sd.items() if not k.startswith(('gate', 'WIR', 'SPA', 'PK', 'BOTH')) and k != 'eye'}, **organ(seed)}      # a brain reared with another organ, given this one (a look, not a being of its own)
def make(net, seed): return Bd.Born(adopt(Bd.make('wide', seed % 1000).state_dict(), seed)) if net == 'cells' else Er.make(net, seed)
Er.FIXED = Er.FIXED + ('PK1', 'PK2')
class Cells:
    PARTS = ('pk', 'span', 'P', 'P2', 'V', 'cnt', 'last', 'L', 'pri', 'use', 'age', 'X', 'N', 'W')
    def __init__(s, pk, span, sizes, c, out):      # pk: lives x sheets x senses
        B, m, G = pk.shape; z = lambda *d: torch.zeros(B, m, *d, device=DEV); s.pk, s.span, s.B, s.m, s.c, s.out, s.sizes = pk, span, B, m, c, out, sizes; s.b = torch.arange(B, device=DEV); s.own = torch.repeat_interleave(torch.arange(G, device=DEV), torch.tensor(sizes, device=DEV)); s.O = f_.one_hot(s.own, G).float()
        s.P, s.P2, s.V, s.cnt, s.last, s.L, s.pri, s.use, s.age, s.X, s.N, s.W = z(c, len(s.own)), z(c), z(c, out), z(c), z(c), z() + 1 / m, z() + 1 / m, z(), z(), z(c), z(c), z(c); s.sim = None
    def grow(s, c, out):      # more empty cells (and more columns, when the cells carry the matrix): nothing else changes
        dc, do = c - s.c, out - s.out; s.P = f_.pad(s.P, (0, 0, 0, dc)); s.P2, s.cnt, s.last, s.X, s.N, s.W = [f_.pad(x, (0, dc)) for x in (s.P2, s.cnt, s.last, s.X, s.N, s.W)]; s.V = f_.pad(s.V, (0, do, 0, dc)); s.c, s.out = c, out
        if s.sim is not None: s.sim, s.each = f_.pad(s.sim, (0, 0, 0, dc)), f_.pad(s.each, (0, do))
    def ask(s, u, t=None):      # u: lives x questions x senses;  t: the clock, one number
        B, J = u.shape[:2]; m, c = s.m, s.c; q2 = torch.bmm((u * u) @ s.O, s.pk.transpose(1, 2)).transpose(1, 2)[:, :, None]; d2 = q2 + s.P2[..., None] - 2 * torch.bmm(s.P.view(B, m * c, -1), u.transpose(1, 2)).view(B, m, c, J); s.u, s.sim = u, (-KAP / 2 * d2.clamp(min=0)).exp() * (s.cnt > 0)[..., None]; s.tot = s.sim.sum(2)
        s.each = torch.bmm(s.sim.view(B * m, c, J).transpose(1, 2), s.V.view(B * m, c, s.out)).view(B, m, J, s.out) / s.tot.clamp(min=1)[..., None]
        if t is not None and WAKE < 2:
            sm, bc = s.sim.max(2); kn = (sm >= TH).float(); at = lambda v: v.gather(2, bc); s.back = (kn * (t - at(s.W) > REST)).mean((1, 2)) >= WAKE; new = (-TR * ((at(s.X) * kn).sum(2) + .25) / ((at(s.N) * kn).sum(2) + 1)).softmax(1); s.L = torch.where(s.back[:, None], new, s.L); s.W = torch.where(s.sim.amax(3) >= TH, float(t), s.W)
        return (s.each * s.L[:, :, None, None]).sum(1)
    def write(s, which, what, wrong, t):      # which: lives x questions, one-hot of the thing reached / the act taken (all zero: nothing is written);  t: a clock time, one number or one a life
        if s.sim is None: return
        B, m, c, b = s.B, s.m, s.c, s.b; on = which.sum(1); j = which.argmax(1); T = (t if torch.is_tensor(t) else torch.full((B,), float(t), device=DEV))[:, None]; sim, tot, each = s.sim[b, :, :, j], s.tot[b, :, j], s.each[b, :, j]; old = (-s.sim.amax(3) / s.span[..., None]).exp()
        best, bc = sim.max(2); known = best >= TH; need = torch.where(s.cnt > 0, (1 + s.cnt).log() - .5 * (1 + (T[..., None] - s.last).clamp(min=0)).log(), -99.); cc = torch.where(known, bc, need.argmin(2))[..., None]; O = on[:, None]; new = (~known & (O > 0)).float(); hot = torch.zeros_like(sim).scatter_(2, cc, 1.); fresh = hot * new[..., None]
        im = (s.u[b, j][:, None] * s.pk[:, :, s.own]); at = cc[..., None].expand(-1, -1, 1, im.shape[2]); s.P.scatter_(2, at, torch.where(new[..., None, None] > 0, im[:, :, None], s.P.gather(2, at))); s.P2 += fresh * (im.square().sum(2)[..., None] - s.P2); s.cnt *= 1 - fresh; s.cnt += hot * O[..., None]; s.last += hot * O[..., None] * (T[..., None] - s.last)
        s.X *= 1 - fresh; s.N *= 1 - fresh; s.W += fresh * (T[..., None] - s.W); kn = hot * (O * known)[..., None]
        e = what[:, None] - each; x = wrong(e); s.X += kn * x[..., None]; s.N += kn; w = torch.where(known[..., None], RATE * sim / tot.clamp(min=1e-6)[..., None], hot) * O[..., None]; s.V *= (old * (1 - fresh))[..., None]; torch.baddbmm(s.V.view(B * m, c, s.out), w.view(B * m, c, 1), torch.where(known[..., None], e, what[:, None].expand_as(e)).reshape(B * m, 1, s.out), out=s.V.view(B * m, c, s.out))
        z = s.L * (-BETA * (x - x.amin(1, keepdim=True))).exp(); z = z / z.sum(1, keepdim=True).clamp(min=1e-30); s.L = torch.where(O > 0, (1 - ALPHA) * z + ALPHA * s.pri, s.L); s.use, s.age = s.use + O * s.L, s.age + O; return x
    def take(s, idx):
        for k in Cells.PARTS: x = getattr(s, k); setattr(s, k, x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:])))
        s.m = idx.shape[1]; s.sim = None
    def join(s, o):
        for k in Cells.PARTS: setattr(s, k, torch.cat([getattr(s, k), getattr(o, k)], 1))
        s.m += o.m; s.sim = None
class Stretches:
    """what was not foretold, kept whole: SLOTS stretches of at most LEN scenes, from when the being fails to foretell until it foretells again; when full a random old one gives way"""
    def __init__(s, B, dim, out): z = lambda *d: torch.zeros(B, *d, device=DEV); s.u, s.y, s.t, s.len, s.cur, s.open, s.err, s.b = z(SLOTS, LEN, dim), z(SLOTS, LEN, out), z(SLOTS, LEN) + 1e9, z(SLOTS).long(), z().long(), z().bool(), z() + 1, torch.arange(B, device=DEV)
    def keep(s, u, y, miss, t, on, g):
        s.err = torch.where(on > 0, .8 * s.err + .2 * miss, s.err); now = s.err > GATE; new = now & (~s.open | ((s.len[s.b, s.cur] >= LEN) & (PAGE > 0))); free = s.len < 3; spot = torch.where(free.any(1), free.float().argmax(1), torch.randint(0, SLOTS, (len(u),), generator=g, device=DEV)); l = new.nonzero()[:, 0]; s.cur = torch.where(new, spot, s.cur); s.len[l, spot[l]] = 0; s.t[l, spot[l]] = 1e9; s.open = now
        k = s.len[s.b, s.cur]; w = (now & (on > 0) & (k < LEN)).nonzero()[:, 0]; c, kk = s.cur[w], k[w]; s.u[w, c, kk], s.y[w, c, kk], s.t[w, c, kk] = u[w], y[w], float(t); s.len[w, c] = kk + 1
    def line(s): o = s.t.flatten(1).argsort(1)[:, :max(1, int(s.len.sum(1).max()))]; b = s.b[:, None]; return s.u.flatten(1, 2)[b, o], s.y.flatten(1, 2)[b, o], s.t.flatten(1)[b, o], o // LEN
def relive(mem, line, wrong):      # what each guess would have cost in each stretch, had it started empty
    u, y, t, sl = line; cost = torch.zeros(mem.B, SLOTS, mem.m, device=DEV)
    for e in range(t.shape[1]): on = (t[:, e] < 1e8).float(); mem.ask(u[:, e][:, None]); mem.sim = mem.sim * on[:, None, None, None]; x = mem.write(on[:, None], y[:, e], wrong, t[:, e].clamp(max=1e8)); cost.scatter_add_(1, sl[:, e][:, None, None].expand(-1, -1, mem.m), (x * on[:, None])[:, None])
    return cost
def seats(cost, has, nothing, bonus, most):
    B, S, m = cost.shape; left = torch.where(has, nothing, 0.); chosen = torch.zeros(B, m, dtype=torch.bool, device=DEV); b = torch.arange(B, device=DEV)
    for _ in range(most):
        gain = (torch.where(has, left, 0.)[..., None] - cost).clamp(min=0).mul(has[..., None]).sum(1) + bonus; g, w = torch.where(chosen, -1., gain).max(1); yes = g > PRICE
        if not yes.any(): break
        chosen[b[yes], w[yes]] = True; left = torch.where(yes[:, None], torch.minimum(left, cost[b, :, w]), left)
    return chosen
def night(mem, sc, g, wrong, always=None):
    B, M, G = mem.B, mem.m, mem.pk.shape[2]; line = sc.line(); has = sc.len >= 3; R = lambda *d: torch.rand(*d, generator=g, device=DEV)
    if line[2].shape[1] < 4: return
    def tidy(c): c[..., 0] = torch.where(c.sum(2) == 0, 1., c[..., 0]); return c if always is None else c.index_fill(2, torch.tensor([always], device=DEV), 1.)
    nothing = torch.zeros(B, SLOTS, device=DEV).scatter_add_(1, line[3], wrong(line[1]) * (line[2] < 1e8)); pool = Cells(mem.pk, mem.span, mem.sizes, mem.c, mem.out); cost = relive(pool, line, wrong); b = torch.arange(B, device=DEV)[:, None]; fresh = torch.zeros(B, M, dtype=torch.bool, device=DEV)
    for _ in range(GEN):
        par = cost.gather(1, torch.multinomial(has.float() + 1e-6, KIDS, True, generator=g)[..., None].expand(-1, -1, cost.shape[2])).argmin(2); f = R(B, KIDS) < FRESH; c = torch.where(f[..., None], (R(B, KIDS, G) < PG).float(), (pool.pk[b, par] - (R(B, KIDS, G) < MUT).float()).abs())
        sp = torch.where(f, LO * (HI / LO) ** R(B, KIDS), (pool.span[b, par] * (.5 * torch.randn(B, KIDS, generator=g, device=DEV)).exp()).clamp(LO, HI)); kid = Cells(tidy(c), sp, mem.sizes, mem.c, mem.out); cost = torch.cat([cost, relive(kid, line, wrong)], 2); pool.join(kid); fresh = torch.cat([fresh, f], 1)
    if os.environ.get('DICE') == '1': cost = cost.gather(2, R(B, 1, pool.m).argsort(2).expand(-1, SLOTS, -1))      # control: the same night, but which guess gets the credit is drawn by lot
    old = torch.arange(pool.m, device=DEV)[None] < M; S = seats(cost, has, nothing, KEEPB * old.float(), M - TURN); merit = mem.use / mem.age.clamp(min=1); score = 1e3 * S + torch.cat([1 + merit, torch.zeros(B, pool.m - M, device=DEV)], 1); top = (R(B, pool.m) * (fresh & ~S)).topk(TURN, 1); score.scatter_add_(1, top.indices, 500. * (top.values > 0))
    keep = score.topk(M, 1).indices; best = torch.where(S[:, None], cost, 1e9).argmin(2); cnt = torch.zeros(B, pool.m, device=DEV).scatter_add_(1, best, has.float()) * S
    for k in Cells.PARTS: setattr(pool, k, torch.cat([getattr(mem, k), getattr(pool, k)[:, M:]], 1))
    pool.pri = (cnt + A0 / M) / (cnt.sum(1, keepdim=True) + A0); pool.take(keep); pool.pri = pool.pri / pool.pri.sum(1, keepdim=True); pool.L = pool.pri.clone()
    for k in Cells.PARTS: setattr(mem, k, getattr(pool, k))
    mem.W = mem.W - 2 * REST; mem.sim, mem.earned = None, S.float().sum(1).mean().item()
JUDGE = E('JUDGE', 'feeling')      # what a sheet must foretell to be heard. feeling: how it felt; belly: how much the belly rose or fell since the last beat (over .15). Never told to the being itself: the last number of a word decides only whose voice is heard
SC1 = torch.cat([torch.ones(D + K), torch.full((2,), r2), torch.ones(W), torch.full((FE,), .7)]).to(DEV); SC2 = torch.cat([torch.ones(A), torch.full((2,), r2), torch.ones(W), torch.full((FE,), .7)]).to(DEV)      # so that one sense differing is about as far as another
@torch.no_grad()
def live(net, p, plan, g, hid=False, harm=None, act=False, reset=False, beats=L, worlds=None, carry=None):
    if net != 'cells': return Er.live(net, p, plan, g, hid, harm, act, reset, beats, worlds)
    if len(plan) > GROUP:
        parts = [live(net, {k: v[a:a + GROUP] for k, v in p.items()}, plan[a:a + GROUP], g, hid, None if harm is None else harm[a:a + GROUP], act, reset, beats, worlds, carry) for a in range(0, len(plan), GROUP)]; return [torch.cat(z) for z in zip(*parts)]
    assert all(q == plan[0] for q in plan), 'one home per flock'; M = len(plan); (k, n), = plan[0].items(); N = M * n; w = (worlds or I.WORLDS[k])(N, g, hid); i = torch.arange(N, device=DEV); V = lambda x: x.view(M, 1, n, *x.shape[1:]); felt = torch.zeros(N, FE, device=DEV); Z = [[] for _ in range(12)]; both = p['BOTH'].repeat_interleave(n, 0)[:, None]; AE = EYE.expand(N, A, A); asks = bool(both.any()); carry = act if carry is None else carry      # carry: the cells hold the matrix instead of the lessons
    ex = lambda q: p[q].repeat_interleave(n, 0); born = lambda: (torch.zeros(M, n, H, device=DEV), Cells(ex('PK1'), ex('SPA1'), ONE, STEP if carry else C1, STEP if carry else Q + 1), Cells(ex('PK2'), ex('SPA2'), TWO, min(C2, beats), A) if asks else None); h, one, two = born(); les, raw, AA = torch.zeros(N, beats, Q, device=DEV), torch.zeros(N, beats, 1, device=DEV), []; I_ = torch.eye(beats, device=DEV) if carry else None
    was = w.store.clone(); sleep = SLEEP and not carry and beats > NIGHT and not reset; sc, gn = Stretches(N, sum(ONE), Q + 1) if sleep else None, torch.Generator(device=DEV).manual_seed(77); wrong1 = (lambda e: torch.bmm(e, raw[:, :e.shape[2]])[..., 0] ** 2) if carry else (lambda e: e[..., -1] ** 2); wrong2 = lambda e: e.square().sum(-1) / 2; uj = None
    if harm is not None: w.harm = harm.repeat_interleave(n)
    for t in range(beats):
        w.sense(); rest = torch.stack([w.store, w.lamp], 1); al = w.alive.float(); hit, came, went = felt[:, D:D + K], felt[:, D:D + A], felt[:, D + A:D + 2 * A]; now = torch.cat([rest, w.sound, felt], 1)
        if reset: h, one, two = born()
        y = Bd.core(p, torch.cat([V(w.look).flatten(3), V(w.sound), V(rest), V(felt)], 3), h); h = y[:, 0]; le = torch.tanh(lin(p, 'post', y)).view(N, Q); came_of = ((w.store - was) / I.GAIN)[:, None] if JUDGE == 'belly' else felt[:, -1:]; was = w.store.clone(); les[:, t], raw[:, t] = le, came_of; carry and t and t % STEP == 0 and one.grow(t + STEP, t + STEP); what = I_[t, :one.out].expand(N, -1) if carry else torch.cat([le, came_of], 1)
        if sleep and t: sc.keep(uj.gather(1, hit.argmax(1)[:, None, None].expand(-1, -1, uj.shape[2]))[:, 0], what, (what[:, -1] - said.gather(1, hit.argmax(1)[:, None])[:, 0]) ** 2, t, hit.sum(1), gn)
        one.write(hit, what, wrong1, t)
        if asks: two.write(went, came, wrong2, t)
        if sleep and t and t % NIGHT == 0: night(one, sc, gn, wrong1)
        uj = torch.cat([w.look, E3.expand(N, K, K), now[:, None].expand(-1, K, -1)], 2) * SC1; rec = one.ask(uj, t); q = torch.bmm(rec, les[:, :one.out]) if carry else rec[..., :Q]; said = rec[..., -1]; M_ = AE
        if carry: AA.append(f_.pad(rec, (0, beats - one.out)))
        if asks: T_ = two.ask(torch.cat([AE, now[:, None].expand(-1, A, -1)], 2) * SC2, t); M_ = both * (T_ + (1 - T_.sum(-1, keepdim=True)) * AE) + (1 - both) * AE
        lg, v, _ = heads(p, V(w.look), V(w.sound), y, V(q), V(M_)); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1)
        rw, e, ok, pr, _ = w.step(a); [z.append(x) for z, x in zip(Z, (w.look, rest, felt, w.sound, a, lp[i, a], v.reshape(N), rw, al, ok.float(), pr.float(), M_))]
        felt = torch.cat([f_.pad(w.look, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], rw[:, None] * 10], 1) * al[:, None]
    Z = [torch.stack([y.view(M, n, *y.shape[1:]) for y in z], 1) for z in Z]; return Z + ([torch.stack(AA, 1).view(M, n, beats, K, beats)] if carry else [])
def learn(net, p, opt, Z, g, *a, **k): return Er.learn('ears' if net == 'cells' else net, p, opt, Z, g, *a, **k)      # flock.learn, word for word
F.make, F.live, F.learn = make, live, learn; F.HID.update(cells=H)
stack = lambda seeds: (lambda sd: {k: torch.stack([q[k] for q in sd]).to(DEV) for k in sd[0] if k != 'eye'})([make('cells', s).state_dict() for s in seeds])
if __name__ == '__main__' and sys.argv[1] == 'check':
    p = stack([1, 1002, 3]); p['read.weight'] = p['read.weight'] * 5; n = E('N', 64); go = lambda **k: live('cells', p, [{'U': n}] * 3, torch.Generator(device=DEV).manual_seed(1), act=True, **k); Z = go(); own = lambda o: o.log_softmax(3).gather(3, Z[4][..., None])[..., 0]; lg, v, fo = whole_life(p, *Z[:4], Z[12], Z[11]); al = Z[8]; big = lambda x: [round(float(y), 6) for y in (x.abs() * al).amax((1, 2))]
    print('three births (second one asks both questions). beat by beat against one stroke, largest difference: wishes', big(own(lg) - Z[5]), 'worth', big(v - Z[6])); Y = go(carry=False); print('cells that carry the matrix against cells that carry the lessons: same acts', bool((Y[4] == Z[4]).all()), 'wishes', big(Y[5] - Z[5]), 'worth', big(Y[6] - Z[6]))
    print('with question one silent', big(own(whole_life(p, *Z[:4], Z[12] * 0, Z[11])[0]) - Z[5]), '; with question two silent', big(own(whole_life(p, *Z[:4], Z[12], EYE.expand_as(Z[11]))[0]) - Z[5]), '| learnt weights', sum(v[0].numel() for k, v in p.items() if k not in Er.FIXED), flush=True)
elif __name__ == '__main__' and sys.argv[1] == 'time':
    n, seeds = int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')]; p = stack(seeds); opt = F.Adam(p); g = torch.Generator(device=DEV).manual_seed(1); S = torch.cuda.synchronize
    for i in range(3): S(); t0 = time.time(); Z = live('cells', p, [{'U': n}] * len(seeds), g, act=True); S(); t1 = time.time(); m1 = torch.cuda.max_memory_allocated() / 1e9; learn('cells', p, opt, Z, g); S(); print(len(seeds), 'births,', n, 'lives each: living', round(t1 - t0, 2), 's, learning', round(time.time() - t1, 2), f's | peak {m1:.1f} GB living, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB in all', flush=True)
elif __name__ == '__main__':
    src = open('flock.py', encoding='utf-8').read(); body = src[src.index("if __name__ == '__main__':"):].replace("if __name__ == '__main__':", 'if True:', 1); exec(compile(body, 'flock.py main', 'exec'), vars(F))
