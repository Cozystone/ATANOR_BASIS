"""(12-30 05:45, seat 기억; no card) called_lean.py found: with the memory of the birth brain in hand, the links of the copies that lost coming-when-called hardly move the act at the look of a call (-.02 of the log-chance).  So what is lost must lie in what the looks BEFORE the call become under the changed links.  Here:
 1. one and the same life at home (seen, heard and felt as the birth brain lived it: 60 looks, then a call every ten) is gone through by every copy's own links from the child's memory on: chance of the called thing at the first call, at the later ones; and the same when only the look of the call is its own (memory of the birth brain);
 2. the leaning of the act at a later call on the links THROUGH the 64 looks before it: does it foretell the loss, copy by copy;
 3. how loosely the turned rule holds these links, now and if the home of nobody ('$', and 'ㅎ' where food stays long) were among what is kept, measured by the acts; and what the ways really gone would have been under that measure (same lessons, other measure, same first-order gain): what change at the calls would be left.
python called_lean2.py TAG PART LIVES"""
import os, sys, time, torch; TAG, PART, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); ME = 'WORK/memory_seat/'; LH = 'WORK/life_home'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', LH + '/rooms']; sys.argv = ['x', '-']
import plain_5 as J, infant2 as I, home_room as H, home_more, home_ways, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, nights; torch.set_num_threads(2); t0 = time.time(); OP = 1901858568
Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); NM = torch.load(ME + 'shapes.pt', map_location='cpu')['names']; NL = max(b for _, a, b, _ in NM); P0 = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); OFF = {k: (a, b, z) for k, a, b, z in NM if k in P0}; rest = {k: v for k, v in P0.items() if k not in OFF}
flat = lambda p: torch.cat([p[k].reshape(len(p[k]), -1).float() if k in p else torch.zeros(1, b - a) for k, a, b, z in NM], 1); named = lambda x: {**{k: v.expand(len(x), *v.shape[1:]) for k, v in rest.items()}, **{k: x[:, a:b].reshape(len(x), *z) for k, (a, b, z) in OFF.items()}}
th0 = flat(P0); B = torch.load(f'{LH}/{TAG}/d{PART}.pt', map_location='cpu', weights_only=False); arms = list(torch.load(f'{LH}/{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']); D = torch.cat([flat({k: v[None] for k, v in b.items()}) for b in B]) - th0; WARM, CALLS = 60, 8
def step(p, x, st): return J.beat(p, x[..., :24].reshape(*x.shape[:2], 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], st, OP)
def row(w, felt): z = lambda k, *d: getattr(w, k).float() if torch.is_tensor(getattr(w, k)) else torch.zeros(len(felt), *d); return torch.cat([w.look.flatten(1).float(), z('sound', 8), w.store.float()[:, None], z('lamp')[:, None], felt], 1)
@torch.no_grad()
def home():
    w = I.WORLDS['^'](N, torch.Generator().manual_seed(13), True); w.floor, w.harm, w.NAP = .2, 1., 0; w.role, w.o, w.store = (Z[x].repeat(N, *[1] * (Z[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = Z['mean'][None].repeat(N, 1, 1); w.heard = torch.tensor(Z['heard'])[None].repeat(N, 1); st = start(1); felt = Z['felt'].repeat(N, 1); g = torch.Generator().manual_seed(14); g2 = torch.Generator().manual_seed(77); X, To, S = [], [], []; p = named(th0)
    for t in range(WARM + 10 * CALLS):
        c = t >= WARM and (t - WARM) % 10 == 0
        if c: new = (w.role.argmin(1) + 1 + torch.randint(0, 2, (N,), generator=g2)) % 3; w.do('feed', new); w.do('call', new)
        w.sense(); x = row(w, felt); lk = w.look.clone(); al = w.alive.clone()
        if c or t == WARM + 40 - 63: S.append((t, st))
        lg, _, _, st = step(p, x[None], st); a = torch.multinomial(lg.reshape(N, 4).softmax(1), 1, generator=g)[:, 0]; X.append(x)
        if c: To.append((w.o == new[:, None]).float().argmax(1))
        r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, w.savour, al.float())
    return torch.stack(X), torch.stack(To), dict(S)
start = lambda m: tuple(x.repeat(m, N, *[1] * (x.dim() - 2)) for x in Z['st'])
X, To, S = home(); LATE = 4      # the fifth call
@torch.no_grad()
def through(th):      # -> brains x calls: chance of the called thing among all four acts, and rest
    p = named(th); m = len(th); st = start(m); out = []
    for t in range(len(X)):
        lg, _, _, st = step(p, X[t][None].expand(m, -1, -1), st)
        if t >= WARM and (t - WARM) % 10 == 0: q = lg.reshape(m, N, 4).softmax(2); out.append(torch.stack([q.gather(2, To[(t - WARM) // 10][None, :, None].expand(m, N, 1))[..., 0].mean(1), q[..., 3].mean(1)], 1))
    return torch.stack(out, 1)
@torch.no_grad()
def only_the_look(th): p = named(th); m = len(th); return torch.stack([step(p, X[t][None].expand(m, -1, -1), tuple(s.expand(m, *s.shape[1:]) for s in S[t]))[0].reshape(m, N, 4).softmax(2).gather(2, To[(t - WARM) // 10][None, :, None].expand(m, N, 1))[..., 0].mean(1) for t in range(WARM, len(X), 10)], 1)
def leaning(x, st, pick, last):      # x looks x samples x 51, st: every sample as a copy of its own ; last: only the last act, else the acts of all looks -> samples x links
    n = x.shape[1]; leaf = th0.expand(n, -1).clone().requires_grad_(); p = named(leaf); L = 0.
    for t in range(len(x)):
        lg, _, _, st = step(p, x[t][:, None], st)
        if not last or t == len(x) - 1: l = lg.reshape(n, 4).log_softmax(1); a = pick if last else torch.multinomial(l.detach().exp(), 1, generator=pick)[:, 0]; L = L + l.gather(1, a[:, None]).sum()
    return torch.autograd.grad(L, leaf)[0]
R, Q = through(torch.cat([th0, th0 + D])), only_the_look(torch.cat([th0, th0 + D])); print('%.0f s' % (time.time() - t0), flush=True)
t1 = WARM + 10 * LATE; s1 = S[t1 - 63]; Gf = torch.cat([leaning(X[t1 - 63:t1 + 1, i:i + 8], tuple(s[0, i:i + 8][:, None].clone() for s in s1), To[LATE, i:i + 8], True) for i in range(0, N, 8)]); G0 = torch.cat([leaning(X[:WARM + 1, i:i + 8], tuple(s[0, i:i + 8][:, None].clone() for s in start(1)), To[0, i:i + 8], True) for i in range(0, N, 8)]); fore, fore0 = Gf @ D.T, G0 @ D.T; print('%.0f s for the leaning through 64 looks' % (time.time() - t0), flush=True)
@torch.no_grad()
def record(room, n, seed):      # lives of 64 looks from an empty memory, lived by the birth brain
    w = I.WORLDS[room](n, torch.Generator().manual_seed(seed), True); w.floor, w.harm, w.room, w.wide = .2, 1., room, 1; st, felt, g, out = J.fresh(1, n, opts=OP), torch.zeros(n, 17), torch.Generator().manual_seed(seed + 1), []; p = named(th0)
    for t in range(64): w.sense(); x = row(w, felt); lk = w.look.clone(); al = w.alive.clone(); lg, _, _, st = step(p, x[None], st); a = torch.multinomial(lg.reshape(n, 4).softmax(1), 1, generator=g)[:, 0]; r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, w.savour if hasattr(w, 'savour') else r, al.float()); out.append(x)
    return torch.stack(out)
gen = torch.Generator().manual_seed(3); acts = lambda x: torch.cat([leaning(x[:, i:i + 8], J.fresh(8, 1, opts=OP), gen, False) for i in range(0, x.shape[1], 8)])
K = {k: acts(record(k, 48, 100 + i)) for i, k in enumerate(('$', 'ㅎ'))}; K['childhood'] = torch.cat([acts(record(k, 8, 200 + i)) for i, k in enumerate('yIL892ADGHKNPRJm')]); print('%.0f s for what the acts of whole rooms lean on' % (time.time() - t0), flush=True)
Hw = torch.cat([leaning(X[t1 - 63:t1 + 1, i:i + 8], tuple(s[0, i:i + 8][:, None].clone() for s in s1), gen, False) for i in range(0, N, 8)]); K['her own home, called'] = Hw
q = lambda x: '%.3g' % float(x); free = lambda T, G: torch.stack([(T.turn(g[None]) ** 2 * T.W).sum() for g in G]).mean()
def kept(add, weight):      # the measure of childhood and these beside it, as `weight` kinds of sixteen
    T = nights.own(ME + 'axes_one5.pt', NM, 1, free=False)
    if add:
        for k in add: [T.take(g[None] / 64) for g in K[k]]
        T.evening(torch.ones(1, dtype=torch.bool), weight, rooms=1)
    return T
T0 = kept((), 0); print('squares of the leaning: ' + ', '.join(f'{k} {q(v.square().sum(1).mean() / 64 ** 2)}' for k, v in K.items()), '| childhood as the rule knows it', q(T0.F.sum()))
print('chance of the called thing, the same life gone through with its own links: first call, later calls, rests later | only the look of the call its own: later calls | foretold through 64 looks: log-chance at the fifth call, mean and mean square'); names = ['as it is'] + arms
for m, a in enumerate(names): print(f'  {a:30s} {float(R[m, 0, 0]):.2f} {float(R[m, 1:, 0].mean()):.2f} {float(R[m, 1:, 1].mean()):.2f} | {float(Q[m, 1:].mean()):.2f} | ' + (f'{float(fore[:, m - 1].mean()):+.2f} {float(fore[:, m - 1].square().mean()):.2f} | at the first call, through all sixty looks since her own memory: {float(fore0[:, m - 1].mean()):+.2f} {float(fore0[:, m - 1].square().mean()):.2f}' if m else ''))
print('how loosely held (g W g): the act at a call through 64 looks', q(free(T0, Gf)), '| acts of childhood', q(free(T0, K['childhood'][::4])))
less = torch.stack([T0.turn(d[None])[0] / T0.W[0] for d in D])      # the lessons themselves (sum of pushes, seen along the axes), as the ways and the measure tell them
for add, weight in ((('$',), 4), (('$', 'ㅎ'), 4), (('ㅎ',), 4), (('ㅎ',), 16), (('her own home, called',), 4), (('her own home, called',), 16)):
    T = kept(add, weight); L0 = torch.cat([T0.turn(l[None], True) for l in less]); new = torch.cat([T.turn(T.W * T.turn(l[None]), True) for l in L0]); gain = (L0 * D).sum(1) / (L0 * new).sum(1); new = new * gain[:, None]; f2 = torch.cat([Gf, G0]) @ new.T
    print(f'  kept beside childhood: {" ".join(add):24s} as {weight:2d} kinds | held {q(free(T, Gf))} | what the same lessons would have changed at the calls, mean square, copy by copy: ' + ' '.join('%.2f' % float(x) for x in f2.square().mean(0)), flush=True)
print('%.0f s' % (time.time() - t0)); torch.save(dict(R=R, Q=Q, fore=fore, fore0=fore0, Gf=Gf, G0=G0, D=D, arms=arms, K=K), ME + 'kt/called_lean2.pt')
