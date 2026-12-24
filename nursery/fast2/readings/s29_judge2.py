"""s28 with a reader that also holds every private record a touched-only memory could keep from the very same touches: the felt amounts, and the worths five touched-only straight sheets (the infant's own kind of memory with nothing of the other look written) would give to the two things.
An answer counts with weight 1 / (that reader's chance for the truth) where the chance lies in .1 .. .9.  Anything decided from touched-only records scores .50; more than .50 = it kept WHO beat WHOM.
beside it: right on the asked pairs where all four private records (mean, count of hurts, last hurt, RW .5) point to the wrong one, also asked at 44.
   python s29_reader2.py able|habits|odd|brains:SET,SET|fact2:U[:first|second]|files:OPTS:FILE,FILE  LIVES"""
import sys, time, json
from s28_reader import *
import plain_2 as J      # the slow judge that also knows the hand map born unsure (gift 8)
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 41; t0 = time.time(); SHEETS = ((.017, .105, 1.), (0., .067, .979), (.3, .3, 1.), (.45, .15, .98), (.5, .5, .9))
def private(codes, base, R):
    """codes N x 6 x 44, base N x 6 x 8, R N x 44 felt change. returns N x 6 x (2 + 5)"""
    N = len(codes); i = torch.arange(N); hit = (codes == 2) | (codes == 3); on = hit.any(1); c = hit.float().argmax(1); y = torch.where(codes[i[:, None], c, torch.arange(44)[None]] == 2, 1., -1.) * on; S, C = torch.zeros(N, 6), torch.zeros(N, 6); out = []
    for t in range(44): S[i, c[:, t]] += R[:, t] * on[:, t]; C[i, c[:, t]] += on[:, t]
    out += [S, S / C.clamp(min=1)]
    for up, dn, keep in SHEETS:
        w = torch.zeros(N, 8)
        for t in range(44): d = base[i, c[:, t]]; e = torch.where(y[:, t] > 0, up, dn) * (y[:, t] - (w * d).sum(1)) * on[:, t]; w = w * keep + e[:, None] * d
        out.append((base @ w[:, :, None])[..., 0])
    return torch.stack(out, 2)
def reader2(codes, P_, seed=0, steps=400, wide=64):
    N = len(codes); X = torch.cat([torch.stack([feats(codes[:, j]) for j in range(6)], 1), P_], 2); X = (X - X.mean((0, 1))) / X.std((0, 1)).clamp(min=1e-3); A_ = torch.stack([X[:, a] for a, _ in PAIRS], 1); B_ = torch.stack([X[:, b] for _, b in PAIRS], 1); fx = X.shape[2]; p = torch.zeros(N, 3); half = torch.arange(N) % 2; g = torch.Generator().manual_seed(seed)
    for h in (0, 1):
        tr = torch.where(half != h)[0]; te = torch.where(half == h)[0]; k = len(tr) // 6; va, tr = tr[:k], tr[k:]; W0 = torch.zeros(fx, 1, requires_grad=True); W1 = (torch.randn(2 * fx, wide, generator=g) / (2 * fx) ** .5).requires_grad_(); b1 = torch.zeros(wide, requires_grad=True); W2 = (torch.randn(wide, 1, generator=g) * .1).requires_grad_(); f = lambda a, b: (torch.tanh(torch.cat([a, b], -1) @ W1 + b1) @ W2 + a @ W0)[..., 0]; lo_ = lambda ix: f(A_[ix], B_[ix]) - f(B_[ix], A_[ix]); ps = [W0, W1, b1, W2]; opt = torch.optim.Adam(ps, .01, weight_decay=1e-4); best = (9e9, None)
        for s_ in range(steps):
            for q in opt.param_groups: q['lr'] = .01 * (1 - s_ / steps) + .0005
            ix = tr[torch.randint(0, len(tr), (min(len(tr), 3000),), generator=g)]; l = F_.softplus(-lo_(ix)).mean(); opt.zero_grad(); l.backward(); opt.step()
            if s_ % 25 == 24:
                with torch.no_grad(): v = float(F_.softplus(-lo_(va)).mean())
                if v < best[0]: best = (v, [x.detach().clone() for x in ps])
        with torch.no_grad():
            for x, z in zip(ps, best[1]): x.data = z
            p[te] = lo_(te).sigmoid()
    return p, float(-p.clamp(1e-6, 1).log().mean())
def four(codes, ok):
    """right on the pairs where mean, count of hurts, last hurt and RW .5 all choose the wrong one"""
    y = (codes == 2).float() - (codes == 3).float(); on = y != 0; M = y.sum(2) / on.float().sum(2).clamp(min=1); Hc = (codes == 3).float().sum(2); LH = ((codes == 3).float() * (torch.arange(44) + 1)).amax(2); v = torch.zeros(codes.shape[:2])
    for t in range(44): v = v + .5 * on[..., t] * (y[..., t] - v)
    z = torch.stack([(M[:, a] < M[:, b]) & (Hc[:, a] > Hc[:, b]) & (LH[:, a] > LH[:, b]) & (v[:, a] < v[:, b]) for a, b in PAIRS], 1); k = int(z.sum()); r = float(ok[z].mean()) if k else float('nan'); mi = torch.stack([M[:, a] < M[:, b] for a, b in PAIRS], 1); return r, se(r, k) if k else float('nan'), k / ok.numel(), float(ok[mi].mean())
def report2(nm, codes, ok, base, R, forced=None):
    p, loss = reader2(codes, private(codes, base, R)); r, e, u = weigh(ok, p); r4, e4, s4, mi = four(codes, ok); s = f"{nm:42s} asked at 44: right {float(ok.mean()):.3f} misled {mi:.3f} | reader alone {float((p > .5).float().mean()):.3f} | WEIGHED {r:.3f} ±{e:.3f} (on {u:.2f}) | FOUR WRONG {r4:.3f} ±{e4:.3f} (on {s4:.2f})"
    if forced is not None: rf, ef, _ = weigh(forced, p); f4 = four(codes, forced); s += f" | made to choose {float(forced.mean()):.3f} misled {f4[3]:.3f} WEIGHED {rf:.3f} ±{ef:.3f} FOUR {f4[0]:.3f}"
    print(s + f' | {time.time() - t0:.0f} s', flush=True); return r, e, r4
@torch.no_grad()
def live44b(rule, n, seed=21, **k):
    g = torch.Generator().manual_seed(seed); Base.floor = .2; w = Room(n, g, True); b = rule(n, 6, g, **k); b.base = w.base; i = torch.arange(n); codes = torch.zeros(n, 6, 44, dtype=torch.uint8); R = torch.zeros(n, 44)
    for t in range(44):
        w.sense(); lo, hi = w.lo, w.hi
        if isinstance(b, Ideal): b.see(lo, hi, w.far)
        x, y_ = b.worth(lo, hi); d = x - y_; tie = torch.rand(n, generator=g) < .5; ok = torch.where(d.abs() < 1e-7, tie, d > 0); r, *_ = w.step(torch.where(ok, w.gs, w.bs)); c, o = torch.where(ok, lo, hi), torch.where(ok, hi, lo); codes[i, c, t] = torch.where(ok, 2, 3).to(torch.uint8); codes[i, o, t] = 1; R[:, t] = r * 10; b.learn(c, o, torch.where(ok, 1., -1.), r * 10)
    Base.floor = 0.; out = []
    for a, z in PAIRS: x, y_ = b.worth(torch.full((n,), a), torch.full((n,), z)); d = x - y_; out.append(torch.where(d.abs() < 1e-7, (torch.rand(n, generator=g) < .5).float(), (d > 0).float()))
    return codes, torch.stack(out, 1), w.base, R
@torch.no_grad()
def brains44b(p, n, seed, opts):
    M = len(p['where']); N = M * n; g = torch.Generator().manual_seed(seed); Base.floor = .2; w = Room(N, g, True); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=opts); felt = torch.zeros(N, 17); i = torch.arange(N); codes = torch.zeros(N, 6, 44, dtype=torch.uint8); R = torch.zeros(N, 44)
    for t in range(44):
        w.sense(); look, al = w.look, w.alive.clone(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); a = lg.reshape(N, A).argmax(1); r, e, *_ = w.step(a); R[:, t] = r * 10; tg, tb = a == w.gs, a == w.bs; codes[i, w.lo, t] = torch.where(tg, 2, torch.where(tb, 1, 4)).to(torch.uint8); codes[i, w.hi, t] = torch.where(tb, 3, torch.where(tg, 1, 4)).to(torch.uint8); felt = J.felt_of(look, e, a, r, al.float()); led = st[3].view(N, A, A); led[i[al], a[al]] = torch.eye(A)[e[al]]
    w.sense(); ok, fo = [], []
    for a_, z in PAIRS: o = w.order(); look = torch.stack([w.base[:, a_], w.base[:, z], torch.zeros(N, D)], 1)[i[:, None], o]; gs, bs = (o == 0).float().argmax(1), (o == 1).float().argmax(1); lg, *_ = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); lg = lg.reshape(N, A); ok.append((lg.argmax(1) == gs).float()); fo.append((lg[i, gs] > lg[i, bs]).float())
    Base.floor = 0.; return codes.view(M, n, 6, 44), torch.stack(ok, 1).view(M, n, 3), w.base.view(M, n, 6, 8), R.view(M, n, 44), torch.stack(fo, 1).view(M, n, 3)
ABLE = [('ABLE two-sided delta .1', Two, dict(a=.1)), ('ABLE two-sided delta .3', Two, dict(a=.3)), ('ABLE one-sided with pair error .7', OneErr, dict(a=.7)), ('ABLE sheet, both sides (best for the exam)', Sheet, dict(beta=1., up=.041, dn=.836, keep=.999)), ('ABLE sheet, both sides (best for living)', Sheet, dict(beta=1., up=.644, dn=.545, keep=1.)), ('ABLE sheet, beta .5', Sheet, dict(beta=.5, up=.041, dn=.836, keep=.999)), ('ABLE sheet, beta .25', Sheet, dict(beta=.25, up=.015, dn=.248, keep=.9962)), ('pairs by heart + chain', Pairs, dict(rest='infer')), ('IDEAL', Ideal, {})]
class RWb(Rule):
    def learn(s, c, o, y, r): v = s.V[s.i, c]; s.V *= .9782; s.add(s.V, c, torch.where(y > 0, .003, .377) * (y - v))
HABITS = [('dice', Guess, {}), ('mean of outcomes', Mean, {}), ('mean of felt change', MeanFelt, {}), ('last outcome', Last, {}), ('RW touched .1', Ema, dict(a=.1)), ('RW touched .5', Ema, dict(a=.5)), ('RW a+ .003 a- .377 keep .978', RWb, {}), ('shun what hurt last', LastHurt, {}), ('shun what hurt most often', Hurts, {}), ('take what I took last', LastTaken, {}), ('take what fed last', LastFed, {}), ('first outcome', First, {}), ('sheet, touched only (best for the exam)', Sheet, dict(beta=0., up=.017, dn=.105, keep=1.)), ('sheet, touched only (0, .067, .979)', Sheet, dict(beta=0., up=0., dn=.067, keep=.9788)), ('sheet, touched only (.1, .4, 1) not in the reader', Sheet, dict(beta=0., up=.1, dn=.4, keep=1.)), ('sheet, touched only (0, .004, .998) not in it', Sheet, dict(beta=0., up=0., dn=.004, keep=.998)), ('sheet, touched only (.4, .1, .99) not in it', Sheet, dict(beta=0., up=.4, dn=.1, keep=.99)), ('value transfer k=1 (uses the partner)', Transfer, dict(k=1.)), ('pairs by heart, dice on far', Pairs, dict(rest='guess'))]
if __name__ == '__main__':
    what, n = sys.argv[1], int(sys.argv[2]); kind, *rest = what.split(':')
    if kind in ('able', 'habits'):
        for nm, r, k in (ABLE if kind == 'able' else HABITS): report2(nm, *live44b(r, n, **k))
    if kind == 'odd':
        q = torch.load(ME / 'odd_habits.pt'); z = torch.tensor([report2(f"odd one-sided habit {j}", *live44b(Odd, n, seed=31, up=float(q['ap'][j]), dn=float(q['am'][j]), keep=float(q['keep'][j]), co=q['co'][j])) for j in range(len(q['ap']))]); print(f"odd habits: weighed right, mean {float(z[:, 0].mean()):.3f}, highest {float(z[:, 0].max()):.3f}; four wrong, highest {float(z[:, 2].max()):.3f}; both over .60: {int(((z[:, 0] > .6) & (z[:, 2] > .6)).sum())}")
    if kind in ('brains', 'fact2', 'files'):
        if kind == 'brains': groups = [(SETS[k], names(SETS[k]), 0) for k in rest[0].split(',')]
        elif kind == 'files': fs = rest[1].split(','); groups = [(fs[i:i + 4], [os.path.basename(f)[:-3] for f in fs[i:i + 4]], int(rest[0])) for i in range(0, len(fs), 4)]
        else: J_ = json.load(open('trial/fact2.json')); js = {op: [j for j in J_ if int(j['gifts']) == op] for op in (3, 7)}; groups = [([f"out/snap/f2_{j['rooms']}_{j['seed']}_u{rest[0]}.pt" for j in part], [f"fact2 {j['seed']} u{rest[0]}" for j in part], op) for op in (3, 7) for part in (js[op][:4], js[op][4:])]; groups = groups[:2] if rest[1:] == ['first'] else groups[2:] if rest[1:] == ['second'] else groups
        for fs, nm, op in groups:
            c, ok, base, R, fo = brains44b(J.load(fs), n, SEED, op)
            for m, x in enumerate(nm): report2(x, c[m], ok[m], base[m], R[m], fo[m])
