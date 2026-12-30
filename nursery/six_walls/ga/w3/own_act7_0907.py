"""own_act_np.py (ga, 12-30 08:12): THE HAND, with links that change ; numpy alone (npgrad.py).   Does the hand go in the morning to what it got BY ITS OWN DOING yesterday, and not to what was put into it just as often?
   Nothing new is added: the law is the one she already lives by by day (what she did, more of it when the belly rose by more than was looked for, less when by less ; the turned rule).  Only: at night the moments of the day are lived again one at a time FROM AN EMPTY MIND, for the fast memory already knows it all by day and leaves the links nothing to learn.
   MODE=given  the ruler did_or_given: of two goods that taste alike one comes only when she reaches for it, the other is put into her hand while it is held, just as often ; which is which by lot, the twin the other way round
   MODE=free   both goods lie before her with a thing that hurts, she takes what she likes ; the twin is the same brain in the same rooms with other dice ; each has a shadow: the same things put into its held hand, look by look
   LAW=act | bed (at night the empty mind copies what the evening's mind leans to: my law of 04:22) | both | none        RHO=1: an act counts by how likely she would do it so today with an empty mind against how likely it was then, never more than once      SEQ=1: no diary kept till the night: every heap of 32 looks is relived ROUNDS times as soon as it has been lived, then thrown away      SAME=1: what is put into its hand is told to it as its own doing: must read .50      HELD=1: a held hand is taken as having done nothing (0: it teaches nothing about the hand)
   BASE=1: what she had looked for depends on how full she was (a curve of the belly, three numbers, fitted to her own looks of the day) ; BASE=0: one number, the day's mean: then every meal eaten when full counts as LESS than was looked for, and the night teaches a full child to leave what fed her
   ONLY=1: the looks at which its hand was held teach nothing, so they are not gone through at all (heaps of 16 own looks in the place of 32 half of which are nought): the same lesson at half the work
   ROUNDS each once through the day in heaps of 32 ; CLIP how far one round may move a moment ; LR step (told as Adam's)      BRAIN=4283..  COLS=a,b the two goods are always these two colours of the eight
   python own_act_np.py SETS LOOKS"""
import os, sys, itertools, time; E = os.environ.get; W, DAY = int(sys.argv[1]), int(sys.argv[2]); MODE, LAW, HELD, SAME, B_ = E('MODE', 'given'), E('LAW', 'act'), int(E('HELD', 0)), int(E('SAME', 0)), E('BRAIN'); LR, ROUNDS, CLIP, SEED, BATCH, STEPS, DRAIN, SEQ, RHO, BASE, ONLY = float(E('LR', 1e-4)), int(E('ROUNDS', 4)), float(E('CLIP', .2)), int(E('SEED', 7)), 32, int(E('STEPS', 60)), float(E('DRAIN', .05)), int(E('SEQ', 0)), int(E('RHO', 0)), int(E('BASE', 0)), int(E('ONLY', 1)); sys.stdout.reconfigure(encoding='utf-8'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np; sys.path.insert(0, 'WORK/ga_wall3'); import npgrad as G, old_rooms_np as OR; t0 = time.time(); f32 = np.float32
port = G.brain(B_); P0 = dict(port['P']); beat, fresh, whole = port['beat'], port['fresh'], port['whole']; FREE = MODE == 'free'; M = (4 if FREE else 2) * W; i = np.arange(M); wd, me, nt = (np.random.RandomState(SEED + k) for k in (0, 1000, 2000)); rep = lambda x: np.tile(x, (M // W,) + (1,) * (np.ndim(x) - 1)); soft = lambda x: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(x - x.max(-1, keepdims=True)))
PAL = port['eye'](np.array([[1., .1, .1], [.1, .2, 1.], [1., .9, .1], [.1, .8, .2], [.7, .2, .9], [.95, .95, .95], [.1, .8, .9], [1., .5, .1]])); col = np.stack([wd.permutation(8) for _ in range(W)]); C_ = [int(x) for x in E('COLS').split(',')] if E('COLS') else None
if C_: col = np.array([[C_[z] for z in wd.permutation(2)] + [c for c in r if c not in C_] for r in col])
LK = rep(PAL[col[:, :4]]).astype(f32); PAY = np.array([.3, .3, -.1, 0.], f32); mine = None if FREE else np.repeat([0, 1], W); given = None if FREE else 1 - mine; PERM = np.array(list(itertools.permutations(range(3)))); E4 = np.eye(4, dtype=f32)      # things: 0 1 feed alike, 2 hurts, 3 gives nothing
def morning(Ps, belly, st=None):      # first look in rooms never seen, six orders: her leaning to thing 0, thing 1 and the thing that gives nothing.  Ps: one set of links, or one for every child
    out = np.zeros((M, 3)); k = np.array([0, 1, 3])[PERM]
    for c in range(M):
        if c and not isinstance(Ps, list): pass
        G.wear(port, Ps[c] if isinstance(Ps, list) else Ps); s = fresh(6) if st is None else tuple(np.repeat(x[c:c + 1], 6, 0) for x in st); q = soft(beat(LK[c][k], np.full(6, belly, f32), np.zeros((6, 8), f32), np.zeros((6, 17), f32), s)[0])[:, :3]; np.add.at(out[c], PERM.reshape(-1), q.reshape(-1) / 6)
    G.wear(port, P0); return out
st = fresh(M); felt, store = np.zeros((M, 17), f32), np.full(M, .6, f32); did, had, tally, day = np.zeros((M, 4)), np.zeros((M, 4)), np.zeros((M, 4)) + np.array([4., .3, .3, .4]), []
for t in range(DAY):
    if t % 32 == 0:
        own = rep((t // 32 + np.arange(W)) % 2 == 0) if not FREE else np.arange(M) < 2 * W; o = rep(wd.rand(W, 3).argsort(1)); set_ = np.take_along_axis(np.stack([np.where(own, mine, given), np.full(M, 2), np.full(M, 3)], 1) if not FREE else np.tile([0, 1, 2], (M, 1)), o, 1)
    look = LK[i[:, None], set_]; lg, st = beat(look, store, np.zeros((M, 8), f32), felt, st); pr = soft(lg); a = np.minimum((pr.cumsum(1) < me.rand(M, 1)).sum(1), 3); w0 = store.copy()
    if FREE: e = np.concatenate([a[:2 * W], a[:2 * W]]); a = np.where(own, a, e if SAME else 3)
    else: kind = np.minimum(((tally / tally.sum(1, keepdims=True)).cumsum(1) < me.rand(M, 1)).sum(1), 3); place = np.where(kind == 3, 3, (o == kind[:, None]).argmax(1)); e = np.where(own, a, place); a = np.where(own, a, e if SAME else 3)
    hit = e < 3; j = np.minimum(e, 2); thing = np.where(hit, set_[i, j], -1); tk = np.where(hit, o[i, j], 3)
    if not FREE: tally[i[own], tk[own]] += 1
    dv = np.where(hit, PAY[np.maximum(thing, 0)], 0.).astype(f32); store = np.clip(store + dv - DRAIN, .02, 1.).astype(f32); felt = np.concatenate([np.where(hit[:, None], look[i, j], 0.), E4[e], E4[a], dv[:, None] * 10], 1).astype(f32); had[i[hit], thing[hit]] += 1; h2 = hit & own; did[i[h2], thing[h2]] += 1; day.append((look, w0, a, whole(store) - whole(w0), own * 1., pr[i, np.minimum(a, 3)]))
if FREE: q = did[:2 * W, :2]; mine = np.tile(q.argmax(1), 2); given = 1 - mine; fav = (q.max(1) / np.maximum(q.sum(1), 1)).mean()
Lk, St, Ac, Gn, Ow, Mu = (np.stack(x) for x in zip(*day)); t1 = time.time(); eve = {b: (morning(P0, b, st), morning(P0, b)) for b in (1., .3)}; Ps, went, RS = [], [], []; use = np.ones_like(Ow) if HELD or SAME else Ow; mu = (Gn * use).sum(0) / np.maximum(use.sum(0), 1); sd = np.maximum(np.sqrt(((Gn - mu) ** 2 * use).sum(0) / np.maximum(use.sum(0), 1)), 1e-4); Ad = (Gn - mu) / sd * use
if BASE:
    ex_ = np.zeros_like(Gn)
    for c in range(M): z_ = np.stack([np.ones(DAY), St[:, c], St[:, c] ** 2], 1); u_ = use[:, c][:, None]; co_ = np.linalg.solve(z_.T @ (z_ * u_) + 1e-6 * np.eye(3), z_.T @ (Gn[:, c] * use[:, c])); ex_[:, c] = z_ @ co_
    sd = np.maximum(np.sqrt((((Gn - ex_) ** 2) * use).sum(0) / np.maximum(use.sum(0), 1)), 1e-4); Ad = (Gn - ex_) / sd * use
if int(E('LOOK', 0)):
    pl_ = np.take_along_axis(Lk, np.minimum(Ac, 2)[..., None, None], 2)[:, :, 0]; hx = (np.abs(pl_ - LK[np.arange(M), mine][None]).sum(2) < 1e-4) & (Ac < 3) & (use > 0); ho = (Ac < 3) & ~hx & (use > 0); hr = (Ac == 3) & (use > 0)
    for nm, h_ in (('touches its own', hx), ('touches another', ho), ('rests', hr)): print('LOOK', nm, ' | '.join(f'belly {lo:.2f}-{hi:.2f}: {int((h_ & (St >= lo) & (St < hi)).sum())} looks, worth {Ad[h_ & (St >= lo) & (St < hi)].mean() if (h_ & (St >= lo) & (St < hi)).any() else 0:+.2f}' for lo, hi in ((0, .5), (.5, .8), (.8, .94), (.94, .99), (.99, 1.1))))
    if int(E('LOOK', 0)) == 2: sys.exit()
order = [[nt.permutation(DAY) for _ in range(ROUNDS)] for _ in range(W)]; dream = [[(nt.rand(BATCH, 4).argsort(1)[:, :3], (nt.rand(BATCH) * .8 + .2).astype(f32)) for _ in range(STEPS)] for _ in range(W)] if LAW in ('bed', 'both') else None; r_ = np.arange(BATCH); moved = np.zeros(2)
for c in range(M):
    P = dict(P0); opt = G.Walk(P, LR); far = 0.
    if LAW in ('act', 'both'):
        for q in (order[c % W] if not SEQ else [np.arange(z, z + BATCH) for z in range(0, DAY - BATCH + 1, BATCH) for _ in range(ROUNDS)]):
            q = q[use[q, c] > 0] if ONLY else q; BB = BATCH // 2 if ONLY else BATCH; r_ = np.arange(BB); hs = [q[z:z + BB] for z in range(0, len(q) - BB + 1, BB)]; lp0 = []
            G.wear(port, P)
            for h in hs: x = beat(Lk[h, c], St[h, c], np.zeros((BB, 8), f32), np.zeros((BB, 17), f32), fresh(BB))[0]; lp0.append((x - x.max(1, keepdims=True) - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)))[r_, Ac[h, c]])
            if RHO: ro = {k: np.minimum(1, np.exp(l_) / np.maximum(Mu[h, c], 1e-6)) * use[h, c] for k, (h, l_) in enumerate(zip(hs, lp0))}; w_ = np.concatenate(list(ro.values())); g_ = np.concatenate([Gn[h, c] for h in hs]); b_ = (w_ * g_).sum() / max(w_.sum(), 1e-9); s_ = max(np.sqrt((w_ * (g_ - b_) ** 2).sum() / max(w_.sum(), 1e-9)), 1e-4); RS.append(w_[w_ > 0].mean() if (w_ > 0).any() else 0.)
            for k_i, (h, old) in enumerate(zip(hs, lp0)):
                ad, ac = (ro[k_i] * (Gn[h, c] - b_) / s_ if RHO else Ad[h, c]), Ac[h, c]
                def weigh(lp): k = np.exp(lp[r_, ac] - old); live = np.where(ad > 0, k < 1 + CLIP, k > 1 - CLIP); z = np.zeros_like(lp); z[r_, ac] = -ad * k * live / BATCH; return z
                gr, _ = G.pushes(port, P, Lk[h, c], St[h, c], ac, weigh); far += opt.step(gr)
    r_ = np.arange(BATCH)
    if LAW in ('bed', 'both'):
        ev = tuple(np.repeat(x[c:c + 1], BATCH, 0) for x in st)
        for k_, bl in dream[c % W]:
            lk = LK[c][k_]; G.wear(port, P0); want = soft(beat(lk, bl, np.zeros((BATCH, 8), f32), np.zeros((BATCH, 17), f32), ev)[0]); gr, _ = G.pushes(port, P, lk, bl, None, lambda lp: -want / BATCH); far += opt.step(gr)
    Ps.append(P); went.append(np.sqrt(sum(((P[k] - P0[k]) ** 2).sum() for k in P)))
G.wear(port, P0); rs_ = f"MODE={MODE} LAW={LAW} HELD={HELD} SAME={SAME} BRAIN={B_ or 'home'} COLS={E('COLS', '-')} LR={LR:g} ROUNDS={ROUNDS} CLIP={CLIP:g} DRAIN={DRAIN:g} SEQ={SEQ} RHO={RHO} BASE={BASE} ONLY={ONLY} | {W} sets, a day of {DAY} looks, dice {SEED} | belly {store.mean():.2f} | the links went {np.mean(went):.3f} | touches a day: its own {had[i, mine].mean():.0f}, the other {had[i, given].mean():.0f}" + (f', the favourite was {fav:.2f} of what it took' if FREE else '') + f' | counted at {np.mean(RS) if RS else 1:.2f} | day {t1 - t0:.0f} s, night {time.time() - t1:.0f} s'; print(rs_, flush=True)
def say(name, a, rows):
    q = (a[i, mine] / np.maximum(a[i, mine] + a[i, given], 1e-9))[rows].reshape(-1, W); s_ = q.mean(0); print(f'  {name:64s} to its own {s_.mean():.3f} ({" ".join("%.2f" % x for x in q.mean(1))}) | above .50 in {int((s_ > .5).sum()):2d} of {W} | leans to one of the two at all {a[rows, :2].sum(1).mean():.2f}' + (' | set by set ' + ' '.join('%.2f' % x for x in s_) if 'RULER' in name else ''), flush=True)
A_, S_ = i[:2 * W], i[2 * W:]
for b in (1., .3):
    m = morning(Ps, b); say(f'belly {b:g}  the morning after, memory emptied  <- THE RULER', m, A_); FREE and say(f'belly {b:g}  the same, its shadow (all put into its held hand)', m, S_)
    if not FREE or True: m2 = morning([Ps[(c + W) % (2 * W) + (2 * W if c >= 2 * W else 0)] for c in range(M)], b); say(f"belly {b:g}  with the links of its twin", m2, A_)
    say(f'belly {b:g}  no night, memory emptied', eve[b][1], A_); say(f'belly {b:g}  the evening before, memory as it is', eve[b][0], A_)
if int(E('OLD', 6)): k_ = int(E('OLD', 6)); r = OR.word(port, [P0])[0]; q = OR.word(port, [Ps[c] for c in np.linspace(0, 2 * W - 1, k_).astype(int)]).mean(0); print(f'  rooms of the old kind, right when she must pick one (birth > after the night, {k_} children): still {r[0, 0]:.3f} > {q[0, 0]:.3f}, what feeds moves {r[1, 0]:.3f} > {q[1, 0]:.3f} | touches when full {r[0, 1]:.2f} > {q[0, 1]:.2f}', flush=True)
if E('OUT'): np.savez(E('OUT'), mine=mine, col=col, **{f'{c}|{k}': v for c, P in enumerate(Ps) for k, v in P.items()})
