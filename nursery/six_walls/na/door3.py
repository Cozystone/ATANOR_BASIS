"""Letting go, with numbers every brain takes from its own childhood; and a rule that turns midway.  (12-30 05:05, seat na, from door.py; the lead's question: can the chosen numbers go?)
   GIFTDIR=pair_live PAIRS=1 SHEETS=16 python door3.py STRANDS VISITS DICE ROOMS,.. BRAIN..        ROOMS joined by + , or child ; every group is lived uncut, and pair rooms also as new lives whose rule turns at look 48
   1 measure: every brain lives new lives in the rooms of its childhood (dice DICE+77), nothing let go; from what it foretold and what it got, three numbers\n     (first try, 05:06: all five fitted to an uncut life, where the doorways were not told: it took every odd miss for a new room, 'rooms change every 5 acts', and let go all the time: last half .95 -> .59)
   2 arms: -  nothing let go | 6/6 the chosen form | worse the measured form (Gauss), only when it is worse than foretold | t, t-worse the same by Student's law\n     (second try, 05:22: 'own', also when better than foretold, and 'own+', evidence summed over looks: both let go too often in new lives, .95 -> .89 / .89) | FB told where the doorway is (ceiling)"""
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift, torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot as RL, drawrooms, roomsX, roomO; torch.set_num_threads(int(os.environ.get('TH', 6))); torch.set_grad_enabled(False); OP, DEV, GB, GV = gift.OP, I.DEV, J.GB, J.GV; O1 = J.O1; t0 = time.time()
S, VIS, DICE = (int(x) for x in ARG[:3]); GROUPS = ARG[3].split(','); FILES = ARG[4:]; CHILD = 'yIL892ADGHKNPRJm'; RULES = {RL.NAME(r): r for r in RL.PAIRS + RL.ONES}; SHORT = [f.split('/')[-1][:4] + ' ' + f.split('_')[-2][-4:] for f in FILES]; say = lambda *x: print(time.strftime('%H:%M:%S'), *x, flush=True)
one_room = lambda k: type('q', (RL.Lot,), dict(only=RULES[k])) if k in RULES else I.WORLDS[k]
def live(p, told, names, dice, vis, looks=64, turn=0):      # -> had to take one (vis looks M), and first-visit etc. are cut out by the caller
    M = len(told); Q = M * S; V = lambda x: x.view(M, S, *x.shape[1:]); st = J.fresh(M, S, opts=OP); blank = st; store, felt = torch.full((Q,), .5, device=DEV), torch.zeros(Q, 17, device=DEV); g = torch.Generator(device=DEV).manual_seed(dice); rg = torch.Generator().manual_seed(dice); must, hand = torch.zeros(vis, looks, M), torch.zeros(vis, looks, M); told = torch.tensor(told, device=DEV)[:, None, None]
    for v in range(vis):
        ks = [names[x % len(names)] for x in torch.randint(10 ** 6, (S,), generator=rg).tolist()] * M; ws = []
        if v: s5 = torch.where(told, blank[5], st[5]); s5[..., O1 + GV:O1 + GV + 8] = st[5][..., O1 + GV:O1 + GV + 8]; st = (*st[:5], s5, *st[6:])
        for k in sorted(set(ks)): ix = torch.tensor([i for i, x in enumerate(ks) if x == k], device=DEV); w = one_room(k)(len(ix), g, False); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., k, 1, store[ix].clone(); ws.append((ix, w))
        for t in range(looks):
            if turn and t == turn: [setattr(w, 'tab', (w.tab + 1) % 3) for _, w in ws]
            x = {q: torch.zeros(Q, *s, device=DEV) for q, s in (('look', (I.K, I.D)), ('sound', (8,)), ('lamp', ()), ('store', ()), ('alive', ()))}
            for ix, w in ws:
                w.sense()
                for q in x:
                    if torch.is_tensor(getattr(w, q)): x[q][ix] = getattr(w, q).float()
            lg, _, _, st = J.beat(p, V(x['look']), V(x['store']), V(x['lamp']), V(x['sound']), V(felt), st, OP); lg = lg.reshape(Q, I.A); a, mu = lg.argmax(1), lg[:, :3].argmax(1); r_, s_, h_, m_ = (torch.zeros(Q, device=DEV) for _ in range(4)); e_ = torch.zeros(Q, dtype=torch.long, device=DEV)
            for ix, w in ws: b = w.best.clone(); r, e, *_ = w.step(a[ix]); r_[ix] = r.float(); e_[ix] = e; s_[ix] = (w.savour if hasattr(w, 'savour') else r).float(); h_[ix] = (e == b).float(); m_[ix] = (mu[ix] == b).float()
            felt = J.felt_of(x['look'], e_, a, s_ if OP & J.TASTE else r_, x['alive']); hand[v, t], must[v, t] = V(h_).mean(1), V(m_).mean(1)
        for ix, w in ws: store[ix] = w.store.float()
    return must, hand
# 1. the numbers: new lives in the rooms of its childhood, nothing changes in them.  How far does it miss when all is new, how sure is that, how fast does "lately" fade: what foretells the next miss best (the ruler as a variance that is tracked; quasi maximum likelihood)
p = J.load(FILES); B = len(FILES); BOOK = []; old = J.let_go; S0 = S
def writer(p, Fe, Pd, felt, did, late): E = ((J.belief(p, Fe)[..., None] * Pd).sum(2) * felt[..., J.D + J.A:J.D + 2 * J.A]).sum(2, keepdim=True); BOOK.append((E[..., 0].float().cpu(), felt[..., 16].float().cpu(), (did if torch.is_tensor(did) else torch.ones_like(E))[..., 0].float().cpu())); return torch.ones_like(E), late
J.let_go = writer; S = 256; live({**p, 'pair.let': torch.zeros(B, 2, device=DEV)}, [False] * B, list(CHILD), DICE + 77, 1); J.let_go = old; S1, S = S, S0; E, F, did = (torch.stack(x) for x in zip(*BOOK)); m = (E - F) ** 2 * did; T = len(m)
say('new lives in childhood, mean square of the miss by looks 1-4 / 4-8 / 8-16 / 16-32 / 32-64:', ' | '.join(n + ' ' + ' '.join('%.2f' % float(m[a:c, b].sum() / did[a:c, b].sum()) for a, c in ((1, 4), (4, 8), (8, 16), (16, 32), (32, 64))) for b, n in enumerate(SHORT)))
def measure(tail):
    q = torch.tensor([[0., 1., 3.]]).repeat(B, 1).requires_grad_(); opt = torch.optim.Adam([q], .06)
    with torch.enable_grad():
        for it in range(200):
            r0, n0, keep = q[:, 0].exp()[:, None], q[:, 1].exp()[:, None], q[:, 2].sigmoid()[:, None]; R = n = torch.zeros(B, S1); L = 0.
            for t in range(1, T):
                s2 = (R + r0 * n0) / (n + n0); nu = n + n0; l = torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - .5 * (nu * s2).log() - (nu + 1) / 2 * torch.log1p(m[t] / (nu * s2)) if tail else -.5 * (s2.log() + m[t] / s2)
                L = L + (l * did[t]).sum(); k_ = keep ** did[t]; R, n = k_ * R + m[t], k_ * n + did[t]
            opt.zero_grad(); (-L / did.sum() * B).backward(); opt.step()
    q = q.detach(); r0, n0, keep = q[:, 0].exp(), q[:, 1].exp(), q[:, 2].sigmoid(); [say("measured, Student's law" if tail else "measured, Gauss's law", n, '| a new life misses by %.2f (square), as sure as %.1f looks | "lately" is %.0f acts | rooms change once in 64 looks' % (r0[b], n0[b], 1 / (1 - keep[b]))) for b, n in enumerate(SHORT)]
    return lambda one: torch.stack([torch.zeros(B), torch.zeros(B), torch.full((B,), 1 / 64), r0, r0, n0, keep, torch.full((B,), float(one)), torch.zeros(B), *([torch.ones(B)] if tail else [])], 1)
ga, st_ = measure(0), measure(1); OWN = {'worse': ga(1), 't': st_(0), 't-worse': st_(1)}; torch.save({**OWN, 'files': FILES}, f'../na_check/let_{DICE}.pt')
# 2. the arms
ARMS = ['-', '6/6', 'worse', 't', 't-worse', 'FB']; f = lambda x: '%.2f' % float(x)
def rule(a, b): return OWN[a][b] if a in OWN else None
def run(arms, names, vis, looks=64, turn=0):      # copies whose letting go is of the first form live in a flock of their own (two numbers a copy)
    out = {}
    for form in (2, 9, 10):
        A_ = [a for a in arms if (2 if rule(a, 0) is None else len(rule(a, 0))) == form]
        if not A_: continue
        al = [(a, b) for b in range(B) for a in A_]; q = {k: torch.cat([v[b:b + 1] for _, b in al]) for k, v in p.items()}; q['pair.let'] = (torch.stack([rule(a, b) for a, b in al]) if form > 2 else torch.tensor([[6., 6.] if a == '6/6' else [0., 6.] for a, _ in al])).to(DEV); mu, ha = live(q, [a == 'FB' for a, _ in al], names, DICE, vis, looks, turn); out.update({x: (mu[..., i], ha[..., i]) for i, x in enumerate(al)})
    return out
for G in GROUPS:
    names = list(CHILD) if G == 'child' else G.split('+'); o = run(ARMS, names, VIS); say('uncut, rooms', G)
    for b, n in enumerate(SHORT):
        for a in ARMS: mu, ha = o[a, b]; c = lambda x, i, j, v=slice(1, None): f(x[v, i:j].mean()); print(f'  {n} {a:7s} first visit 8-16 {c(mu, 8, 16, 0)} last half {c(mu, 32, 64, 0)} | later visits 4-8 {c(mu, 4, 8)} 8-16 {c(mu, 8, 16)} 16-32 {c(mu, 16, 32)} last half {c(mu, 32, 64)} | by the hand last half {c(ha, 32, 64)}', flush=True)
    if G != 'child':
        o = run(ARMS[:5], names, 1, 112, 48); say('new lives, the rule turns at look 48, rooms', G)
        for b, n in enumerate(SHORT):
            for a in ARMS[:5]: mu = o[a, b][0][0]; print(f'  {n} {a:7s} 40-48 {f(mu[40:48].mean())} | turned: next eight {f(mu[48:56].mean())} 8-16 {f(mu[56:64].mean())} 16-32 {f(mu[64:80].mean())} 32-64 {f(mu[80:].mean())}', flush=True)
say('END %.0f s' % (time.time() - t0))
