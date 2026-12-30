"""own_days_np.py (ga, 12-30 09:20): DOES WHAT IT CHOSE YESTERDAY MAKE WHAT IT CHOOSES TODAY?   numpy alone (npgrad.py), the law of own_act7_np.py (own acts only, relived at night from an empty mind, what was looked for depends on the belly)
Two bodies of ONE brain (twins: the same links to the last digit) live in the same rooms, the same orders, with other dice for the hand alone.  Two goods that feed alike and a thing that hurts always lie before it.  Nobody asks anything: it takes what it likes.
Every morning, memory emptied, rooms of an order never seen: how much it leans to good 0 rather than good 1.  All that can differ between twins on the first morning is yesterday.
   foretold     among pairs whose yesterdays differ (share of good 0 by more than .1): in how many the morning differs the same way (nothing in it: .50)
   to its own   its leaning to what it took more of yesterday (.50 if nothing)
   LOT=1        the hand is moved by lot all day and told as its own doing: a day of nobody's choosing
   DAYS  LOOKS a day  SETS of twins      BRAIN COLS as in own_act7 ; WAKE=1: the memory is emptied for good every morning (0: it goes on living with its memory, only the exam empties it)
   python own_days_np.py SETS LOOKS DAYS"""
import os, sys, itertools, time; E = os.environ.get; W, DAY, DAYS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); B_, LR, ROUNDS, CLIP, SEED, BB, DRAIN, LOT, WAKE = E('BRAIN'), float(E('LR', 1e-4)), int(E('ROUNDS', 16)), float(E('CLIP', .2)), int(E('SEED', 7)), 16, float(E('DRAIN', .05)), int(E('LOT', 0)), int(E('WAKE', 0)); sys.stdout.reconfigure(encoding='utf-8'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np; sys.path.insert(0, 'WORK/ga_wall3'); import npgrad as G, old_rooms_np as OR; t0 = time.time(); f32 = np.float32
port = G.brain(B_); P0 = dict(port['P']); beat, fresh, whole = port['beat'], port['fresh'], port['whole']; M = 2 * W; i = np.arange(M); wd, me, nt = (np.random.RandomState(SEED + k) for k in (0, 1000, 2000)); rep = lambda x: np.tile(x, (2,) + (1,) * (np.ndim(x) - 1)); soft = lambda x: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(x - x.max(-1, keepdims=True)))
PAL = port['eye'](np.array([[1., .1, .1], [.1, .2, 1.], [1., .9, .1], [.1, .8, .2], [.7, .2, .9], [.95, .95, .95], [.1, .8, .9], [1., .5, .1]])); col = np.stack([wd.permutation(8) for _ in range(W)]); C_ = [int(x) for x in E('COLS').split(',')] if E('COLS') else None
if C_: col = np.array([[C_[z] for z in wd.permutation(2)] + [c for c in r if c not in C_] for r in col])
LK = rep(PAL[col[:, :4]]).astype(f32); PAY = np.array([.3, .3, -.1, 0.], f32); PERM = np.array(list(itertools.permutations(range(3)))); E4 = np.eye(4, dtype=f32)
def morning(Ps, belly):      # first look in rooms never seen, six orders, an empty mind: to good 0, to good 1, to a thing that gives nothing
    out = np.zeros((M, 3)); k = np.array([0, 1, 3])[PERM]
    for c in range(M): G.wear(port, Ps[c]); q = soft(beat(LK[c][k], np.full(6, belly, f32), np.zeros((6, 8), f32), np.zeros((6, 17), f32), fresh(6))[0])[:, :3]; np.add.at(out[c], PERM.reshape(-1), q.reshape(-1) / 6)
    return out
def beats(Ps, look, store, felt, st):
    if all(p is Ps[0] for p in Ps): G.wear(port, Ps[0]); return beat(look, store, np.zeros((M, 8), f32), felt, st)
    L, S = [], []
    for c in range(M): G.wear(port, Ps[c]); l, s = beat(look[c:c + 1], store[c:c + 1], np.zeros((1, 8), f32), felt[c:c + 1], tuple(x[c:c + 1] for x in st)); L.append(l); S.append(s)
    return np.concatenate(L), tuple(np.concatenate(x) for x in zip(*S))
Ps = [P0] * M; st, felt, store = fresh(M), np.zeros((M, 17), f32), np.full(M, .6, f32); print(f"BRAIN={B_ or 'home'} COLS={E('COLS', '-')} LR={LR:g} ROUNDS={ROUNDS} DRAIN={DRAIN:g} LOT={LOT} WAKE={WAKE} | {W} pairs of twins, {DAYS} days of {DAY} looks, dice {SEED}", flush=True)
lean = lambda m: m[:, 0] / np.maximum(m[:, 0] + m[:, 1], 1e-9); past = []
for d in range(DAYS):
    if WAKE: st, felt = fresh(M), np.zeros((M, 17), f32)
    rec, took = [], np.zeros((M, 4))
    for t in range(DAY):
        if t % 32 == 0: o = rep(wd.rand(W, 3).argsort(1))
        look = LK[i[:, None], o]; lg, st = beats(Ps, look, store, felt, st); pr = soft(lg) if not LOT else np.tile(np.array([.3, .3, .3, .1]), (M, 1)); a = np.minimum((pr.cumsum(1) < me.rand(M, 1)).sum(1), 3); w0 = store.copy(); hit = a < 3; j = np.minimum(a, 2); th = np.where(hit, o[i, j], -1); dv = np.where(hit, PAY[np.maximum(th, 0)], 0.).astype(f32); store = np.clip(store + dv - DRAIN, .02, 1.).astype(f32)
        felt = np.concatenate([np.where(hit[:, None], look[i, j], 0.), E4[a], E4[a], dv[:, None] * 10], 1).astype(f32); took[i[hit], th[hit]] += 1; rec.append((look, w0, a, whole(store) - whole(w0)))
    Lk, St, Ac, Gn = (np.stack(x) for x in zip(*rec)); order = [[nt.permutation(DAY) for _ in range(ROUNDS)] for _ in range(W)]; new = []; far = []
    for c in range(M):
        z_ = np.stack([np.ones(DAY), St[:, c], St[:, c] ** 2], 1); ex = z_ @ np.linalg.solve(z_.T @ z_ + 1e-6 * np.eye(3), z_.T @ Gn[:, c]); Ad = (Gn[:, c] - ex) / max((Gn[:, c] - ex).std(), 1e-4); P = dict(Ps[c]); opt = G.Walk(P, LR)
        for q in order[c % W]:
            r_ = np.arange(BB); hs = [q[z:z + BB] for z in range(0, DAY - BB + 1, BB)]; lp0 = []; G.wear(port, P)
            for h in hs: x = beat(Lk[h, c], St[h, c], np.zeros((BB, 8), f32), np.zeros((BB, 17), f32), fresh(BB))[0]; lp0.append((x - x.max(1, keepdims=True) - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)))[r_, Ac[h, c]])
            for h, old in zip(hs, lp0):
                ad, ac = Ad[h], Ac[h, c]
                def weigh(lp): k = np.exp(lp[r_, ac] - old); live = np.where(ad > 0, k < 1 + CLIP, k > 1 - CLIP); z = np.zeros_like(lp); z[r_, ac] = -ad * k * live / 32; return z
                gr, _ = G.pushes(port, P, Lk[h, c], St[h, c], ac, weigh); opt.step(gr)
        new.append(P); far.append(np.sqrt(sum(((P[k] - P0[k]) ** 2).sum() for k in P)))
    sh = took[:, 0] / np.maximum(took[:, 0] + took[:, 1], 1); ys = sh[:W] - sh[W:]; line = f"day {d + 1} | took good 0, good 1, hurts {took[:, 0].mean():.0f} {took[:, 1].mean():.0f} {took[:, 2].mean():.0f}, its favourite {np.maximum(sh, 1 - sh).mean():.2f} of it ; twins' yesterdays differ by {np.abs(ys).mean():.2f}"; own_ = np.where(sh > .5, 1, -1)
    for b in (1., .3):
        old, now = (lean(morning(p, b)) for p in (Ps, new)); df, d0 = now[:W] - now[W:], old[:W] - old[W:]; big = np.abs(ys) > .1; S_ = np.where(sh > .5, now, 1 - now); O_ = np.where(sh > .5, old, 1 - old); clr = np.abs(sh - .5) > .05
        line += f" || belly {b:g}: twins differ {np.abs(df).mean():.3f} (the morning before {np.abs(d0).mean():.3f}), foretold in {int((np.sign(df) == np.sign(ys))[big].sum())} of {int(big.sum())}, r {np.corrcoef(df, ys)[0, 1] if ys.std() > 0 and df.std() > 0 else 0:.2f} ; to its own {S_[clr].mean():.3f} (before the night {O_[clr].mean():.3f})"
    Ps = new; print(line + f' | links went {np.mean(far):.2f} | {time.time() - t0:.0f} s', flush=True); print('   yesterday, share of good 0 (twin one / twin two): ' + ' '.join('%.2f/%.2f' % x for x in zip(sh[:W], sh[W:])) + ' ; this morning, full: ' + ' '.join('%.2f/%.2f' % x for x in zip(*(lambda q: (q[:W], q[W:]))(lean(morning(Ps, 1.))))), flush=True)
G.wear(port, P0); k_ = 4; r = OR.word(port, [P0])[0]; q = OR.word(port, [Ps[c] for c in np.linspace(0, M - 1, k_).astype(int)]).mean(0); print(f'rooms of the old kind, right when she must pick one (birth > after the days, {k_} children): still {r[0, 0]:.3f} > {q[0, 0]:.3f}, what feeds moves {r[1, 0]:.3f} > {q[1, 0]:.3f}', flush=True)
if E('OUT'): np.savez(E('OUT'), col=col, **{f'{c}|{k}': v for c, P in enumerate(Ps) for k, v in P.items()})
