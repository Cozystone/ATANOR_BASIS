"""When somebody answers late: the learning of WHEN alone, in a tiny model of the calling life (no brain; 12-30 05:58, speech).  Same schedule, same belly, same learner as life_np3.py; her hand and her word are right 9 times in 10.
Every setting: LIVES pairs (heard / yoked: gets what the other's calls bring, never what its own do)          python tiny_late.py LIVES LOOKS SEED LATE"""
import numpy as np, sys, time; N, T, SEED, LATE = [int(x) for x in sys.argv[1:5]]; sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -30, 30))); whole = lambda b: 1 - (1 - b) ** 2
def life(gam, lam, rp, rv, feel='two', clock=0, cost=.02, wait=0, sign=0, norm=0, T=T, late=LATE, seed=SEED, bias=-2.2, mix=0, burst=0):
    rs = np.random.RandomState(seed); n = 2 * N; h, y = np.arange(N), np.arange(N) + N; one = lambda: np.tile(rs.rand(N), 2); store = np.full(n, .6); held = np.zeros(n, bool); left = np.tile(16 + rs.randint(0, 13, N), 2); lis = one() < .75; since = np.full(n, 99); Q = [np.zeros(n) for _ in range(late)]; coming = np.zeros(n); tch = np.zeros(n)
    fa = lambda: np.concatenate([np.stack([np.ones(n), 4 * (store - .5)] + ([1 - 2 * tch] if feel == 'three' else []) + ([2. * (coming > 0)] if sign else []), 1), (since < wait)[:, None] * 1. if wait else np.zeros((n, 0))], 1)
    fc = lambda f: np.concatenate([f, (since[:, None] == np.arange(clock)).astype(float)] + ([np.stack([f[:, 1] ** 2 - 1, f[:, 1] * (1 - 2 * tch), 1 - 2 * tch], 1)] if mix else []), 1)
    f = fa(); g = fc(f); th, ea = np.zeros_like(f), np.zeros_like(f); ph, ec = np.zeros_like(g), np.zeros_like(g); th[:, 0] = bias; V0 = np.zeros(n); gain = np.zeros(n); words = np.zeros(n); sc = np.ones(n); R = np.zeros((6, 2, 6)); H = T // 6
    for t in range(T):
        left = left - 1; sw = left <= 0; held = held ^ sw; left = np.where(sw, np.where(held, 6 + np.tile(rs.randint(0, 15, N), 2), 6 + np.tile(rs.randint(0, 11, N), 2)), left); lis = np.where(sw, one() < .75, lis)
        f = fa(); g = fc(f); V = (g * ph).sum(1); d = 10 * (gain - cost * words) + gam * V - V0
        if norm: sc = .999 * sc + .001 * d * d; d = d / np.sqrt(sc) * norm
        ph += rv * d[:, None] * ec / 6; th += rp * d[:, None] * ea; p = sg((f * th).sum(1)); v = (rs.rand(n) < p).astype(float); ec = gam * lam * ec + g; ea = gam * lam * ea + (v - p)[:, None] * f; V0 = V; since = np.where(v > 0, 0, since + 1); good = v * (one() < .9); Q.append(good); got = Q.pop(0) * held * lis; got[y] = got[h]; coming = sum(Q) if sign else coming
        if sign: coming = np.where(held & lis, coming, 0); coming[y] = coming[h]
        eat = np.where(held, got, (store < .75) & (rs.rand(n) < .85)); a = held; low = a & (store < .4)
        for q, s in enumerate((h, y)): R[min(t // H, 5), q] += [(v * low)[s].sum(), low[s].sum(), (v * a)[s].sum(), a[s].sum(), (store * a)[s].sum(), (v * ~a)[s].sum()]
        w0 = whole(store); store = np.clip(store + .3 * eat - .05, .02, 1); gain = whole(store) - w0; words = v; tch = np.where(held, eat, 1.) * 1.
    x = R[-1]; return dict(hungry=(round(x[0, 0] / x[0, 1], 3), round(x[1, 0] / x[1, 1], 3)), arms=(round(x[0, 2] / x[0, 3], 3), round(x[1, 2] / x[1, 3], 3)), belly=(round(x[0, 4] / x[0, 3], 2), round(x[1, 4] / x[1, 3], 2)), th=np.round(th[h].mean(0), 1).tolist())
if __name__ == '__main__':
    t0 = time.time(); show = lambda name, **k: print(f'{name:58s}', life(**k), f'{time.time() - t0:.0f}s', flush=True)
    show('as it is .9 x .8', gam=.9, lam=.8, rp=.05, rv=.05); show('.97 x .95', gam=.97, lam=.95, rp=.05, rv=.05); show('.9 x 1', gam=.9, lam=1., rp=.05, rv=.05); show('.95 x 1', gam=.95, lam=1., rp=.05, rv=.05)
    show('clock 12', gam=.9, lam=.8, rp=.05, rv=.05, clock=12); show('clock 12, fast critic .3', gam=.9, lam=.8, rp=.05, rv=.3, clock=12); show('clock 12, .95 x .95 fast critic .3', gam=.95, lam=.95, rp=.05, rv=.3, clock=12); show('clock 12, .95 x .9, critic .3, hand .1', gam=.95, lam=.9, rp=.1, rv=.3, clock=12)
    show('clock 12 + wait 6 looks', gam=.95, lam=.9, rp=.05, rv=.3, clock=12, wait=late if (late := LATE + 1) else 1); show('clock 12 + wait, hand .1', gam=.95, lam=.9, rp=.1, rv=.3, clock=12, wait=LATE + 1)
    show('sign: the lamp lit until it comes', gam=.9, lam=.8, rp=.05, rv=.05, sign=1); show('sign, critic .3', gam=.9, lam=.8, rp=.05, rv=.3, sign=1); show('sign, .95 x .9, critic .3', gam=.95, lam=.9, rp=.05, rv=.3, sign=1)
