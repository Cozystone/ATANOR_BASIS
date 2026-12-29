"""cry17b.py (ga, 12-30 06:30) : line 17 again, mended.  In the first exam the twin got its things one look late and so 9 % fewer.  Here it gets them in the SAME look (after seat speech's mouth/lag.py, his numpy voice; his loop, the day is his line by line).
The day     B pairs a block.  heard: held in arms and calling, what it calls for comes.  yoked: the same good, in the same look, whatever it does itself.  Six numbers of the mouth change while it lives.
The night   nothing is kept but the six numbers
The morning memory and sheet emptied ; the pair (and a third with the numbers they were born with) stand in the SAME room with the same names, the same dice ; WARM looks at home with the mouth still, so that names are heard afresh ; then 400 looks, now in reach, now in arms.  Nobody comes, nothing is learnt.  Who calls?
Blocks      plain | no belly | no empty hand | no loudness | no lately | only 'always 1' | five of noise
   python cry17b.py PAIRS LOOKS SEED_DAY SEED_MORNING"""
import os, sys, time, json; os.environ.setdefault('OPENBLAS_NUM_THREADS', '4'); sys.path.insert(0, 'WORK/audit/mouth'); sys.stdout.reconfigure(encoding='utf-8')
from port import *; T0 = time.time(); B, T, SEED, SEED2 = (int(x) for x in sys.argv[1:5]); f32 = np.float32
BL = [('plain', []), ('no belly', [1]), ('no empty hand', [2]), ('no loudness', [3]), ('no lately', [4, 5]), ("only 'always 1'", [1, 2, 3, 4, 5]), ('five of noise', None)]; C = len(BL)
un = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01)
def cells(x): o = np.concatenate([un(x), np.zeros_like(x[..., :1])], -1); return (o[..., :, None] * o[..., None, :]).reshape(*x.shape[:-1], 81)
def live(n, T, seed, th, mask, noisy, day, pair=None, warm=0):      # day: learning, heard and yoked (the second half) ; else the morning: `pair` twins share one world and one dice
    k_ = n // pair if pair else n; rs = np.random.RandomState(seed); same = (lambda x: np.tile(x, (pair,) + (1,) * (x.ndim - 1))) if pair else (lambda x: x); R = lambda *s: same(rs.rand(k_, *s)); I = lambda lo, hi: same(rs.randint(lo, hi, k_)); Nr = lambda *s: same(rs.randn(k_, *s)); i = np.arange(n); half = n // 2; h, y_ = slice(0, half), slice(half, n)
    c = R(3, 3); base = eye(c / np.maximum(c.max(2, keepdims=True), 1e-3)); name = 1.4 * unit(Nr(3, 8)).astype(f32); say_ = lambda k: (1.4 * unit(name[i, np.maximum(k, 0)] + .1 * Nr(8)) * (k >= 0)[:, None]).astype(f32)
    o = R(3).argsort(1); food = I(0, 3); store = (.3 + .5 * R()).astype(f32); felt = np.zeros((n, 17), f32); met = np.full(n, -1); told = np.full(n, -1); st = fresh(n); held = np.zeros(n, bool); left = 16 + I(0, 13); mob = R() < .9; lis = R() < .75; says = R() < .5; S = np.zeros((n, 8, 81), f32); th = th.copy(); ph, ea, ec = (np.zeros((n, 6)) for _ in range(3)); called, touched, V0, words, ready, gain = (np.zeros(n) for _ in range(6)); wave = np.zeros((n, 6)); A = {}
    def add(k, val, on): a = A.setdefault(k, [np.zeros(n), np.zeros(n)]); a[0] += val * on; a[1] += on
    for t in range(T + warm):
        W = t < warm; left = left - 1; sw = left <= 0; held = held ^ sw; left = np.where(sw, np.where(held, 6 + I(0, 15), 6 + I(0, 11)), left); mob = np.where(sw, R() < .7, mob); lis = np.where(sw, R() < .75, lis); ch = sw & (R() < .5); o = np.where(ch[:, None], R(3).argsort(1), o)
        if day: held[y_], left[y_] = held[h], left[h]
        else: lis[:] = False
        hd, mb = (np.zeros(n, bool), np.ones(n, bool)) if W else (held, mob)
        look = base[i[:, None], o]; snd = np.where((told >= 0)[:, None], say_(told), np.where((mb & ~hd)[:, None], say_(met), 0.)).astype(f32); lg, st = beat(look, store, snd, felt, st); g = lin('gate', st[0]); tch = (np.abs(felt[:, :8]).sum(1) > 0).astype(float); u = cells(felt[:, :8]); keep, firm = sg(g[:, 1] + 3.), 2 * sg(g[:, 0] + .5) * (np.abs(snd).sum(1) > 0) * tch; S = (S * keep[:, None, None] + ((snd - (S @ u[..., None])[..., 0]) * firm[:, None])[..., None] * u[:, None]).astype(f32)
        j = lg.argmax(1); can = (j < 3).astype(float) * (not W); m = (S @ cells(look[i, np.minimum(j, 2)])[..., None])[..., 0]; loud = np.sqrt((m * m).sum(1) + 1e-6); touched = .9 * touched + tch; f = np.stack([np.ones(n), 4 * (store - .5), 1 - 2 * tch, 2 * loud - 1, 2 * called / (1 + called) - 1, touched / 5 - 1], 1)
        wave = .95 * wave + .31 * Nr(6); w_ = wave.copy(); w_[:, 0] = 1.; f = np.where(noisy[:, None], w_, f) * mask; p = sg((f * th).sum(1)) * can
        if day: V = (f * ph).sum(1); d = (10 * (gain - .02 * words) + .9 * V - V0) * ready; ph += .05 * d[:, None] * ec / 6; th += .05 * d[:, None] * ea; p = sg((f * th).sum(1)) * can
        v = (R() < p).astype(float); y = 1.4 * unit(m) + .15 * Nr(8)
        if day: ec = .72 * ec + f; ea = .72 * ea + ((v - p) * can)[:, None] * f; V0, words, ready = V, v, np.ones(n)
        called = .9 * called + v; own = np.einsum('nd,nkd->nk', unit(y), name / 1.4); un_ = np.where((v > 0) & (own.max(1) > .6), own.argmax(1), -1); give = np.where(hd & lis, un_, -1)
        if day: give[y_] = np.where(give[h] >= 0, (food[y_] + give[h] - food[h]) % 3, -1)
        pos = np.where(hd, np.where(give >= 0, (o == give[:, None]).argmax(1), 3), j); thing = np.where(pos < 3, o[i, np.minimum(pos, 2)], -1); dv = np.where(thing >= 0, PAY[(thing - food) % 3], 0.).astype(f32); arms = hd.astype(float)
        if not W: add('arms', v, arms); add('hungry', v, arms * (store < .4)); add('full', v, arms * (store > .7)); add('brought', give >= 0, np.ones(n)); add('belly', store, arms); add('names the food', (own.argmax(1) == food) & (own.max(1) > .6), arms * v)
        w0 = whole(store); store = np.clip(store + dv - .05, .02, 1.).astype(f32); gain = whole(store) - w0; not W and add('good brought', gain * (give >= 0), np.ones(n)); one = np.eye(4, dtype=f32)[pos]; act = np.where(hd, give >= 0, True); felt = (np.concatenate([np.where((pos < 3)[:, None], look[i, np.minimum(pos, 2)], 0.), one, one, dv[:, None] * 10], 1) * act[:, None]).astype(f32); met = np.where(hd, -1, thing); told = np.where(says, give, -1); turn = (R() < 1 / 30) & (thing >= 0) & ~hd; food = np.where(turn, (food + 1 + I(0, 2)) % 3, food)
        if day and (t + 1) % (T // 4) == 0: KEEP = A; A = {}; TOT = locals().get('TOT') or {k: [np.zeros(n), np.zeros(n)] for k in KEEP}; [(TOT[k][0].__iadd__(a[0]), TOT[k][1].__iadd__(a[1])) for k, a in KEEP.items()]
    return th, (KEEP, TOT) if day else A
n = 2 * B * C; blk = np.arange(n) % (B * C) // B; mask, noisy = np.ones((n, 6)), np.zeros(n, bool)
for b, (_, off) in enumerate(BL):
    if off is None: noisy[blk == b] = True
    elif off: mask[np.ix_(blk == b, off)] = 0.
born = np.zeros((n, 6)); born[:, 0] = -2.2; th, (last, tot) = live(n, T, SEED, born, mask, noisy, True); r_ = lambda a, s: a[0][s].sum() / max(a[1][s].sum(), 1); pp = lambda a, s: a[0][s] / np.maximum(a[1][s], 1)
print(f'{B} pairs a block, {T} looks, seed {SEED} for the day, {SEED2} for the morning | {time.time() - T0:.0f} s | heard ; its twin (the same things in the same look)'); H = B * C
for b, (nm, _) in enumerate(BL):
    s, q = slice(b * B, b * B + B), slice(H + b * B, H + b * B + B); a_ = last['hungry']; ok = (a_[1][s] > 0) & (a_[1][q] > 0)
    m3 = np.concatenate([mask[s]] * 3); z3 = np.concatenate([noisy[s]] * 3); _, mo = live(3 * B, 400, SEED2 + 100 * b, np.concatenate([th[s], th[q], born[s]]), m3, z3, False, 3, 200); s1, q1, w1 = slice(0, B), slice(B, 2 * B), slice(2 * B, 3 * B); x, z = pp(mo['hungry'], s1), pp(mo['hungry'], q1); o1 = mo['hungry'][1][s1] > 0
    print(f"  {nm:16s} brought in the whole day {tot['brought'][0][s].sum() / B:.1f} ; {tot['brought'][0][q].sum() / B:.1f} (its good {tot['good brought'][0][s].sum() / B:.2f} ; {tot['good brought'][0][q].sum() / B:.2f}) | last quarter, in arms: hungry {r_(last['hungry'], s):.3f} ; {r_(last['hungry'], q):.3f}, full {r_(last['full'], s):.3f} ; {r_(last['full'], q):.3f}, more in {int((pp(a_, s) > pp(a_, q))[ok].sum())} of {int(ok.sum())} | THE MORNING hungry {r_(mo['hungry'], s1):.3f} ; {r_(mo['hungry'], q1):.3f} (born {r_(mo['hungry'], w1):.3f}), full {r_(mo['full'], s1):.3f} ; {r_(mo['full'], q1):.3f}, more in {int((x > z)[o1].sum())} of {int(o1.sum())}, the same in {int((x == z)[o1].sum())} | the six numbers {' '.join('%.1f' % k for k in th[s].mean(0))} ; {' '.join('%.1f' % k for k in th[q].mean(0))}", flush=True)
np.savez(f'WORK/mouth/cry17b_check_{SEED}.npz', th=th, blk=blk)
