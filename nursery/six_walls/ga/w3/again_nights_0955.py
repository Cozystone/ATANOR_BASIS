"""again_nights.py (ga, 12-30 09:50; the lead 09:28): THE SAME KIND OF NIGHT AGAIN AND AGAIN.  Does she receive the later lesson faster than the first?   the law of own_act7_0907.py (line 23) unchanged, all births, arms and children at once on the card (inner.py's J.beat ; the turned rule of memory_seat/keep_turn.py)
A lesson = a day and a night: of two goods that feed alike one comes only by her own hand, the other is put into her held hand just as often (which is which by lot, the twin the other way round) ; at night her own looks are relived from an empty mind, 16 rounds.   Every lesson has things of colours never seen before.   Every morning the memory is emptied: only the links go on.
   true    KK lessons one after the other
   lot     the same days and nights, but which good her own hand brings is drawn anew for every block: nothing to learn about either ; the last lesson is a true one
   new     a child as born at every lesson: she has only that one night (the same rooms, dice, colours)
   tally   one who learns at the same rate from the first day to the last: ratio 1.00 by its making
   L       how far a lesson moved her, in log odds, own against other, the mean of the two twins (what she liked at birth falls out) ; also the evening's (memory as it is, before the night)
   kept    L of an earlier lesson read again after the later ones (does she keep what she got?)
   python again_nights.py SETS LOOKS LESSONS       SEED ROUNDS LR   LAST=1: the last pair is the birth's equally liked one of the eight colours (COLS of line 23), else random too      BIRTHS=home,4283,4284,4285    CPU=1"""
import os, sys, itertools, time; E = os.environ.get; W, DAY, KK = (int(x) for x in sys.argv[1:4]); LR, ROUNDS, CLIP, SEED, BB, DRAIN, LAST, BIRTHS = float(E('LR', 1e-4)), int(E('ROUNDS', 16)), .2, int(E('SEED', 7)), 16, .05, int(E('LAST', 1)), E('BIRTHS', 'home,4283,4284,4285').split(',')
if E('CPU'): os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
S_ = 'WORK/'; sys.argv = ['x', '-']; sys.path.insert(0, S_ + 'mouth'); sys.stdout.reconfigure(encoding='utf-8')
import torch, numpy as np; from inner import J, OP; import eye8; torch.set_num_threads(2); DEV = J.DEV; t0 = time.time(); T_ = lambda x, dt=None: torch.as_tensor(np.asarray(x), device=DEV, dtype=dt)
COLS = dict(home=(0, 6), **{'4283': (3, 5), '4284': (2, 4), '4285': (3, 5)}); RGB = np.array([[1., .1, .1], [.1, .2, 1.], [1., .9, .1], [.1, .8, .2], [.7, .2, .9], [.95, .95, .95], [.1, .8, .9], [1., .5, .1]]); ARMS = ('true', 'lot', 'new'); NB, NA = len(BIRTHS), 3; M = NB * NA * 2 * W; TRUE, LOT, NEW = (np.arange(M) // (2 * W) % NA == k for k in range(3)); birth = np.arange(M) // (2 * W * NA); set_no = np.arange(M) % W; twin = np.arange(M) // W % 2; i = torch.arange(M, device=DEV); PERM = torch.tensor(list(itertools.permutations(range(3))), device=DEV); PAY = torch.tensor([.3, .3, -.1, 0.], device=DEV); E4 = torch.eye(4, device=DEV); wide = lambda x: np.tile(x, (NB * NA * 2,) + (1,) * (np.ndim(x) - 1)); pair = lambda x: np.tile(x, (NB * NA,) + (1,) * (np.ndim(x) - 1))
AX = torch.load(S_ + 'memory_seat/axes_one5.pt', map_location=DEV); NM = torch.load(S_ + 'memory_seat/shapes.pt', map_location='cpu')['names']; NL = max(b for _, a, b, _ in NM); FT = AX['FT'].reshape(-1, NL)[:1].to(DEV); WT = (FT > 0) / (FT + .01 * FT[FT > 0].mean()); USED = (AX['F'].reshape(1, -1) > 0).float().to(DEV); AXU = {k: (l.to(DEV).float(), r.to(DEV).float()) for k, (l, r) in AX['U'].items()}
def turn(g, back=False):
    for k, a, b, z in NM:
        if k in AXU: l, r = AXU[k]; w = g[:, a:b].reshape(-1, *z); g[:, a:b] = (l @ w @ r.T if back else l.T @ w @ r).reshape(-1, b - a)
    return g
class Walk:      # the turned rule, one row a child
    def __init__(s): s.n = 0; s.m = torch.zeros(M, NL, device=DEV); s.v = torch.zeros(M, NL, device=DEV)
    @torch.no_grad()
    def step(s, P):
        d = torch.zeros(M, NL, device=DEV)
        for k, a, b, z in NM:
            if k in P and P[k].grad is not None: d[:, a:b] = P[k].grad.reshape(M, -1); P[k].grad = None
        d *= USED; s.n += 1; s.m.lerp_(d, .1); s.v.lerp_(d.mul_(d), .001); c1, c2 = 1 - .9 ** s.n, 1 - .999 ** s.n; up = (s.m * s.m / c1 ** 2 / ((s.v / c2).sqrt() + 1e-8)).sum(1, keepdim=True); t = turn(s.m / c1); quick = up / (WT * t * t).sum(1, keepdim=True).clamp(min=1e-30); way = turn(t.mul_(WT), True).mul_(USED).mul_(LR * quick)
        for k, a, b, z in NM:
            if k in P: P[k].sub_(way[:, a:b].reshape(P[k].shape))
f_ = lambda b: S_ + f"nursery/out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt"
HOME = torch.load(S_ + 'maker/life_now.pt', map_location='cpu', weights_only=False)['brain'] if 'home' in BIRTHS else None
P0 = J.load([f_(b) if b != 'home' else HOME for b in BIRTHS]); who = T_(birth); born = {k: v[who].clone() for k, v in P0.items()}; P = {k: v.clone().requires_grad_(v.is_floating_point()) for k, v in born.items()}; ZERO = J.fresh(M, 1, opts=OP); fresh = lambda n: tuple(x.expand(M, n, *x.shape[2:]) for x in ZERO); beat = lambda look, sto, snd, fl, s: J.beat(P, look, sto, torch.zeros_like(sto), snd, fl, s, OP)
def paints(k):      # the four things of lesson k: two goods, what hurts, what gives nothing.  Never near a colour of a last pair, nor of one another
    r = np.random.RandomState(SEED + 7000 * k); out = np.zeros((M, 4, 3)); last = LAST and k == KK - 1
    if last:
        col = np.stack([r.permutation(8) for _ in range(W)]); sw = [r.permutation(2) for _ in range(W)]
        for c in range(M): a = COLS[BIRTHS[birth[c]]]; w = set_no[c]; out[c] = RGB[[a[z] for z in sw[w]] + [x for x in col[w] if x not in a][:2]]
        return eye8.look(torch.tensor(out, dtype=torch.float32, device=DEV).reshape(-1, 3)).reshape(M, 4, 8)
    ban = RGB[sorted({c for b in COLS.values() for c in b})]; x = []
    for w in range(W):
        got = []
        while len(got) < 4:
            q = r.rand(3); q /= q.max()
            if all(np.abs(q - y).max() > .3 for y in list(ban) + got): got.append(q)
        x.append(got)
    return eye8.look(torch.tensor(wide(np.array(x)), dtype=torch.float32, device=DEV).reshape(-1, 3)).reshape(M, 4, 8)
@torch.no_grad()
def morning(LK, belly, st=None):      # the first look in rooms never seen, six orders: to good 0, to good 1, to what gives nothing
    s = fresh(6) if st is None else tuple(x.expand(M, 6, *x.shape[2:]) for x in st); k = torch.tensor([0, 1, 3], device=DEV)[PERM]; q = beat(LK[:, k], torch.full((M, 6), belly, device=DEV), torch.zeros(M, 6, 8, device=DEV), torch.zeros(M, 6, 17, device=DEV), s)[0].softmax(2)[..., :3]; return torch.zeros(M, 6, 3, device=DEV).scatter_(2, PERM[None].expand(M, 6, 3), q).mean(1).cpu().numpy()
def L_of(m): z = np.log(np.maximum(m[:, 0], 1e-9) / np.maximum(m[:, 1], 1e-9)); z = np.where(twin == 0, z, -z).reshape(NB, NA, 2, W); return z.mean(2)      # births x arms x sets
mine = np.where(twin == 0, 0, 1); given = 1 - mine; LKs, Ls, Es, KEPT, FAR, BELLY, Ss = [], [], [], [], [], [], []; whole = lambda b: 1 - (1 - b) ** 2
for k in range(KK):
    with torch.no_grad():
        for n_ in P: P[n_][T_(NEW)] = born[n_][T_(NEW)]
    LK = paints(k); LKs.append(LK); wd, me, nt, lt = (np.random.RandomState(SEED + 7000 * k + z) for z in (1, 1000, 2000, 3000)); st = J.fresh(M, 1, opts=OP); felt, store = torch.zeros(M, 17, device=DEV), torch.full((M,), .6, device=DEV); tally = torch.zeros(M, 4, device=DEV) + torch.tensor([4., .3, .3, .4], device=DEV); day = []; lots = LOT & (k < KK - 1); had = torch.zeros(M, 4, device=DEV)
    with torch.no_grad():
        for t in range(DAY):
            if t % 32 == 0:
                own = wide((t // 32 + np.arange(W)) % 2 == 0); o = T_(wide(wd.rand(W, 3).argsort(1))); g_ = np.where(own, mine, given); g_ = np.where(lots, wide(lt.randint(0, 2, W)), g_); set_ = torch.stack([T_(g_), torch.full((M,), 2, device=DEV), torch.full((M,), 3, device=DEV)], 1).gather(1, o); own = T_(own)
            look = LK[i[:, None], set_]; lg, _, _, st = beat(look[:, None], store[:, None], torch.zeros(M, 1, 8, device=DEV), felt[:, None], st); pr = lg[:, 0].softmax(1); u1, u2 = (T_(pair(me.rand(2 * W, 1)), torch.float32) for _ in range(2)); a = (pr.cumsum(1) < u1).sum(1).clamp(max=3); kind = ((tally / tally.sum(1, keepdim=True)).cumsum(1) < u2).sum(1).clamp(max=3); place = torch.where(kind == 3, 3, (o == kind[:, None]).float().argmax(1)); e = torch.where(own, a, place); a = torch.where(own, a, 3)
            hit = e < 3; j = e.clamp(max=2); thing = torch.where(hit, set_[i, j], -1); tk = torch.where(hit, o[i, j], 3); tally[i[own], tk[own]] += 1; dv = torch.where(hit, PAY[thing.clamp(min=0)], 0.); w0 = store.clone(); store = (store + dv - DRAIN).clamp(.02, 1.); had[i[hit], thing[hit]] += 1; felt = torch.cat([torch.where(hit[:, None], look[i, j], 0.), E4[e], E4[a], dv[:, None] * 10], 1); day.append((look, w0, a, whole(store) - whole(w0), own))
    Lk, St, Ac, Gn, Ow = (torch.stack(x) for x in zip(*day)); ev = morning(LK, 1., st); Es.append(L_of(ev)); BELLY.append(St[DAY // 3:].mean(0).cpu().numpy().reshape(NB, NA, 2 * W).mean(2)); u_ = Ow.double(); z_ = torch.stack([torch.ones_like(St), St, St ** 2], 2).double(); A_ = torch.einsum('tmi,tmj,tm->mij', z_, z_, u_) + 1e-6 * torch.eye(3, device=DEV, dtype=torch.float64); co = torch.linalg.solve(A_, torch.einsum('tmi,tm->mi', z_, Gn.double() * u_)); ex = torch.einsum('tmi,mi->tm', z_, co); sd = (((Gn - ex) ** 2 * u_).sum(0) / u_.sum(0)).sqrt().clamp(min=1e-4); Ad = ((Gn - ex) / sd * u_).float()
    opt = Walk(); own_ = np.stack([(np.arange(DAY) // 32 + w) % 2 == 0 for w in range(W)]); z8, z17, fr = torch.zeros(M, BB, 8, device=DEV), torch.zeros(M, BB, 17, device=DEV), fresh(BB); lk_ = lambda h: (Lk[h, i[None]].transpose(0, 1), St[h, i[None]].T); ac_ = lambda h: Ac[h, i[None]].T[..., None]
    for r in range(ROUNDS):
        q = np.stack([(lambda p_, w: p_[own_[w][p_]])(nt.permutation(DAY), w) for w in range(W)]); hs = [T_(wide(q[:, z:z + BB])).T for z in range(0, q.shape[1] - BB + 1, BB)]; olds = []
        with torch.no_grad():
            for h in hs: olds.append(beat(*lk_(h), z8, z17, fr)[0].log_softmax(2).gather(2, ac_(h))[..., 0])
        for h, old in zip(hs, olds): ad = Ad[h, i[None]].T; kk = (beat(*lk_(h), z8, z17, fr)[0].log_softmax(2).gather(2, ac_(h))[..., 0] - old).exp(); (-torch.min(kk * ad, kk.clamp(1 - CLIP, 1 + CLIP) * ad).sum() / 32).backward(); opt.step(P)
    del opt; mo = {b: morning(LK, b) for b in (1., .3)}; Ls.append(np.stack([L_of(mo[1.]), L_of(mo[.3])])); s_ = mo[1.][np.arange(M), mine] / (mo[1.][:, 0] + mo[1.][:, 1]); Ss.append(s_.reshape(NB, NA, 2, W).mean(2)); KEPT.append([L_of(morning(x, 1.)) for x in LKs]); FAR.append(np.sqrt(sum(((P[n_] - born[n_]) ** 2).flatten(1).sum(1) for n_ in P if P[n_].is_floating_point()).detach().cpu().numpy()).reshape(NB, NA, -1).mean(2))
    print(f'lesson {k + 1} of {KK} | {time.time() - t0:.0f} s | card {torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0:.2f} GB | ' + ' | '.join(f"{b}: S " + ' '.join(f'{ARMS[a]} {Ss[-1][z, a].mean():.3f}' for a in range(3)) + ' L ' + ' '.join(f'{Ls[-1][0, z, a].mean():+.2f}' for a in range(3)) for z, b in enumerate(BIRTHS)), flush=True)
print(f'\n{W} sets of twins, {DAY} looks, {KK} lessons, dice {SEED}, LR {LR:g}, rounds {ROUNDS}, last pair {"of line 23" if LAST else "random"} | {time.time() - t0:.0f} s'); Ls, Es = np.stack(Ls), np.stack(Es)      # lessons x bellies x births x arms x sets
pm = lambda x: f'{x.mean():+.2f} (+-{x.std() / max(len(x), 1) ** .5:.2f})'
for z, b in enumerate(BIRTHS):
    x = Ls[:, 0, z]; y = Ls[:, 1, z]; print(f"== {b}\n   L after the night, lesson by lesson, full:  " + ' || '.join(f'{ARMS[a]} ' + ' '.join(f'{v:+.2f}' for v in x[:, a].mean(1)) for a in range(3)) + '\n   hungry:  ' + ' || '.join(f'{ARMS[a]} ' + ' '.join(f'{v:+.2f}' for v in y[:, a].mean(1)) for a in range(3)) + '\n   the evening before (memory as it is), full:  ' + ' || '.join(f'{ARMS[a]} ' + ' '.join(f'{v:+.2f}' for v in Es[:, z, a].mean(1)) for a in range(3)))
    print(f'   THE LAST LESSON full: true {pm(x[-1, 0])}  lot {pm(x[-1, 1])}  new {pm(x[-1, 2])} | true - new {pm(x[-1, 0] - x[-1, 2])} above in {(x[-1, 0] > x[-1, 2]).sum()} of {W} | true - lot {pm(x[-1, 0] - x[-1, 1])} above in {(x[-1, 0] > x[-1, 1]).sum()} of {W} | times as fast as the first night {x[-1, 0].mean() / x[-1, 2].mean():.2f} (lot {x[-1, 1].mean() / x[-1, 2].mean():.2f}, a tally 1.00)')
    if KK > 1: g = x[1:, 0] - x[1:, 2]; print(f'   ALL LATER LESSONS: true - new {pm(g.mean(0))} above in {(g.mean(0) > 0).sum()} of {W} | times as fast {x[1:, 0].mean() / x[1:, 2].mean():.2f} | hungry {y[1:, 0].mean() / y[1:, 2].mean():.2f} | KEPT: the first lesson read after each later night, true ' + ' '.join(f'{KEPT[k][0][z, 0].mean():+.2f}' for k in range(KK)) + ' ; all lessons read at the end ' + ' '.join(f'{KEPT[-1][k][z, 0].mean():+.2f}' for k in range(KK)) + f' | belly in the day true {np.mean([BELLY[k][z, 0] for k in range(1, KK)]):.2f} new {np.mean([BELLY[k][z, 2] for k in range(1, KK)]):.2f} | the links have gone, true ' + ' '.join(f'{FAR[k][z, 0]:.2f}' for k in range(KK)) + ' lot ' + ' '.join(f'{FAR[k][z, 1]:.2f}' for k in range(KK)) + ' new ' + ' '.join(f'{FAR[k][z, 2]:.2f}' for k in range(KK)))
if E('OUT'): np.savez(E('OUT'), Ls=Ls, Es=Es, KEPT=np.stack(KEPT[-1]), Ss=np.stack(Ss))
if E('LINKS_OUT'): torch.save({n_: v.detach().cpu() for n_, v in P.items()}, E('LINKS_OUT'))
