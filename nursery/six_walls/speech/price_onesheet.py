"""price_onesheet.py LIVES HOMES SEED (12-30 11:42 KST, speech): CAN ONE SHEET DO WHAT TWO DO?   No brain, hands by lot.
Now there are two: the ear's sheet (a sound -> the look that goes with it, stays .999 a look) and the eye's guessing sheet (a look -> its sound and its taste, pales .95 a touch, its errors move the eye).
Here one sheet Q (what is seen -> 8 sound numbers and a taste) does both: its errors move the eye ; a call is read off it (which thing in view has its own sound nearest to the sound heard) ; the mouth would read it forwards.
CELLS 8: the look as it is ; 81: every number of the look times every other (and one), as in ear_memory.py.   stay: what stays of it a touch.   firm: how much of an error is written at once.
worlds     kinds (one half of a look is the kind, the other dealt anew at every view) | whole (a thing is a thing: both halves its own, nothing dealt anew: her own home) | pair (kinds of two faces)
read       eye: SAME among SAME and LIKE at the door, chance .50 ; call: which of the three in view is called, chance .33, all along the home (from look 16) ; away: one home, a thing away for AWAY looks, then called at its first return, before it is touched"""
import sys, os, numpy as np; N, H, SEED = (int(x) for x in sys.argv[1:4]); KT, i = 6, np.arange(N); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); I8 = np.eye(8); AWAY = int(os.environ.get('AWAY', 0)); NAMED = float(os.environ.get('NAMED', 1)); T = int(os.environ.get('T', 64)); ONEHOME = os.environ.get('ONEHOME', '0') == '1'
def cell(z): c = np.concatenate([z, np.ones(z.shape[:-1] + (1,))], -1) / 2 ** .5; return (c[..., :, None] * c[..., None, :]).reshape(z.shape[:-1] + (81,))
def cell0(z): c = np.concatenate([z, np.zeros(z.shape[:-1] + (1,))], -1) / 1.01 ** .5; return (c[..., :, None] * c[..., None, :]).reshape(z.shape[:-1] + (81,))
def settle(Q, y, C, turns=8, bias=True):      # backwards: which look does this sound belong to ?   the sheet is asked to and fro a few times
    if C == 8: p = np.einsum('nqd,nq->nd', Q[:, :8], y); return un(p), np.linalg.norm(p, axis=1)
    P = np.einsum('nqc,nq->nc', Q[:, :8], y).reshape(-1, 9, 9); P = (P + P.transpose(0, 2, 1)) / 2; B, l = P[:, :8, :8], P[:, :8, 8]; lam = np.linalg.norm(B, axis=(1, 2))[:, None]
    z = un(l + 1e-6) if bias else un(np.einsum('nij,nj->ni', B, np.ones((len(B), 8))) + 1e-6)
    for _ in range(turns): z = un(np.einsum('nij,nj->ni', B, z) + (l if bias else 0) + lam * z)
    return z, (np.einsum('nqc,nc->nq', Q[:, :8], cell(z) if bias else cell0(z)) * y).sum(1)
def run(world, C=8, stay=.95, firm=.8, eta=.1, two=False, half=True, move=True, sheet2=None, bias=True, turns=8):
    r = np.random.RandomState(SEED); A = np.tile(I8, (N, 1, 1)); eyes, calls, aways, nms = [], [], [], []; Q = np.zeros((N, 9, C)); R = np.zeros((N, 9, 81)); Z2 = np.zeros((N, 9, 81))
    def apart(m=KT):
        o = np.zeros((N, 0, 4))
        for _ in range(m): c = un(r.randn(N, 60, 4)); w = np.einsum('nkd,nmd->nkm', c, o).max(2) if o.shape[1] else np.zeros((N, 60)) - 1; j = np.where((w < .5).any(1), (w < .5).argmax(1), w.argmin(1)); o = np.concatenate([o, c[i, j][:, None]], 1)
        return o
    def faces(m=KT):      # three of one face by two of another
        f = lambda q: (lambda a0, st: np.stack([np.stack([np.cos(a0 + st * j), np.sin(a0 + st * j)], 1) for j in range(q)], 1))(r.rand(N) * 6.283, 6.283 / q); a, b = f(3), f(2); return np.stack([np.concatenate([a[:, j // 2], b[:, j % 2]], 1) / 2 ** .5 for j in range(6)], 1)
    mk = faces if world == 'pair' else apart; paint = lambda k, o: un(un(np.concatenate([k, o], -1)) + .15 * r.randn(*k.shape[:-1], 8) / 8 ** .5)
    eff = lambda: (lambda B: B * 8 ** .5 / np.linalg.norm(B, axis=(1, 2), keepdims=True))(A + I8) if half else A
    see = lambda x: un(np.einsum('nij,n...j->n...i', eff(), x)); fc = (lambda z: z) if C == 8 else (cell if bias else cell0); pics = []
    def exam():
        k = mk()[:, [0, 1, 5]] if world == 'pair' else apart(3); o = apart(3); e = see(paint(k[:, 0], o[:, 0])); a, b = (e * see(paint(k[:, 0], o[:, 1]))).sum(1), (e * see(paint(k[:, 1], o[:, 0]))).sum(1); return (a > b).mean()
    def called(X, y):      # which of these is meant
        z = see(X)
        if two: c = cell_s(y); p = np.einsum('nqc,nc->nq', R, c); return (z * see(p[:, :8])[:, None]).sum(2).argmax(1)
        if sheet2: g = np.einsum('nqc,nkc->nkq', Z2[:, :8], cell(X))
        else: g = np.einsum('nqc,nkc->nkq', Q[:, :8], fc(z))
        return (un(g) * un(y)[:, None]).sum(2).argmax(1)
    cell_s = lambda y: (lambda c: (c[:, :, None] * c[:, None, :]).reshape(len(y), 81))(np.concatenate([y / np.sqrt((y * y).sum(1, keepdims=True) + .01), np.zeros((len(y), 1))], 1))
    for h in range(H):
        if h == 0 or not ONEHOME: k, o, c = mk(), apart(), un(r.randn(N, KT, 8)); food = r.randint(0, KT, N); Q *= 0; R *= 0; Z2 *= 0; left = np.zeros(N, int); tab = seen = None; gone = np.zeros(N, int); clock = 0
        ok = []; tried = 0
        for t in range(T):
            new = left <= 0; pm = r.rand(N, KT).argsort(1) if world != 'whole' else np.tile(np.arange(KT), (N, 1)); P6 = paint(k, o[i[:, None], pm]); q_ = r.rand(N, KT); back = np.zeros(N, bool)
            if AWAY: q_[i, gone] = 2.      # one thing is away
            t6 = q_.argsort(1)[:, :3]
            if AWAY and clock and clock % AWAY == 0: t6[:, 0] = gone; new = np.ones(N, bool); X_ = P6[i[:, None], t6]; aways.append(((called(X_, un(c[i, gone] + .3 * r.randn(N, 8) / 8 ** .5)) == 0).mean(), clock)); gone = (gone + 1 + r.randint(0, KT - 1, N)) % KT
            clock += 1; tab = t6 if tab is None else np.where(new[:, None], t6, tab); s3 = P6[i[:, None], tab]; seen = s3 if seen is None else np.where(new[:, None, None], s3, seen); left = np.where(new, r.randint(2, 7, N), left) - 1
            if t >= 16: w = r.randint(0, 3, N); yy = un(c[i, tab[i, w]] + .3 * r.randn(N, 8) / 8 ** .5); ok.append((called(seen, yy) == w).mean()); pp = see(np.einsum('nqc,nc->nq', R, cell_s(yy))[:, :8]) if two else settle(Q, yy, C, turns, bias)[0]; X9 = paint(k[i[:, None], tab], o[i[:, None], r.rand(N, KT).argsort(1)[:, :3] if world != 'whole' else tab]); pics.append(((see(X9) * pp[:, None]).sum(2).argmax(1) == w).mean())
            a = r.randint(0, 3, N); at = tab[i, a]; x = seen[i, a]; fed = (at == food).astype(float); nm = (r.rand(N) < NAMED); y = np.concatenate([un(c[i, at] + .3 * r.randn(N, 8) / 8 ** .5), 1.4 * fed[:, None]], 1); hear = np.concatenate([np.repeat(nm[:, None], 8, 1), np.ones((N, 1), bool)], 1)
            z = see(x); u = fc(z); er = (y - np.einsum('nqc,nc->nq', Q, u)) * hear
            if C == 8: b = np.einsum('nqc,nq->nc', Q, er)
            else: Qm = Q.reshape(N, 9, 9, 9); c_ = np.concatenate([z, np.ones((N, 1)) * bias], 1) / (2 if bias else 1.01) ** .5; b = np.einsum('nq,nqjk,nk->nj', er, Qm + Qm.transpose(0, 1, 3, 2), c_)[:, :8] / (2 if bias else 1.01) ** .5
            b = b - z * (z * b).sum(1, keepdims=True)
            if move: A = A + eta * b[:, :, None] * x[:, None]; A = A * 8 ** .5 / np.linalg.norm(A, axis=(1, 2), keepdims=True)
            fm = firm if firm > 0 else (.2 + .8 * (1 - np.clip(((y - er / np.maximum(hear, 1e-9) * hear)[:, :8] * un(y[:, :8])).sum(1), 0, 1)))[:, None, None]; Q = stay * Q + fm * er[:, :, None] * u[:, None]
            if two: sc = cell_s(y[:, :8]); p = np.einsum('nqc,nc->nq', R, sc); g = (.2 + .8 * (1 - np.clip(p[:, 8], 0, 1))) * nm; R = .999 * R + ((np.concatenate([x, np.ones((N, 1))], 1) - p) * g[:, None])[:, :, None] * sc[:, None]
            if sheet2: xc = cell(x); e2 = (y - np.einsum('nqc,nc->nq', Z2, xc)) * hear; Z2 = .999 * Z2 + .2 * e2[:, :, None] * xc[:, None]
            go = (fed > 0) & (r.rand(N) < .25); m_ = r.rand(N, KT); m_[i[:, None], tab] = -1; food = np.where(go, m_.argmax(1), food)
        eyes.append(np.mean([exam() for _ in range(8)])); calls.append(np.mean(ok))
    run.pic = np.mean(pics[len(pics) // 2:]); return np.array(eyes), np.array(calls), aways
f = lambda v: ' '.join('%.2f' % x for x in v)
if __name__ == '__main__':
    W = os.environ.get('WORLDS', 'kinds|whole').split('|')
    S_ = dict(a=(('two sheets (now)', dict(two=True)), ('ear 81 .999/.2 + eye sheet', dict(sheet2=True)), ('one, 8, pales .95', dict()), ('one, 8, stays .98', dict(stay=.98)), ('one, 8, stays .999', dict(stay=.999)), ('one, 81, pales .95', dict(C=81)), ('one, 81, stays .98', dict(C=81, stay=.98)), ('one, 81, stays .999', dict(C=81, stay=.999)), ('one, 81, .999, soft .3', dict(C=81, stay=.999, firm=.3)), ('one, 81, still eye', dict(C=81, stay=.999, move=False))),
              g=(('two sheets (now)', dict(two=True)), ('one, 81, .999 .2, bias', dict(C=81, stay=.999, firm=.2)), ('one, 81, .999 .2, her cells', dict(C=81, stay=.999, firm=.2, bias=False)), ('  the same, 3 turns', dict(C=81, stay=.999, firm=.2, turns=3)), ('one, 81, .999 .5, bias', dict(C=81, stay=.999, firm=.5))),
              h=(('two sheets (now)', dict(two=True)), ('one, 81, .999 .5', dict(C=81, stay=.999, firm=.5)), ('one, 81, .999 new wholly', dict(C=81, stay=.999, firm=0)), ('one, 81, .999 .8', dict(C=81, stay=.999, firm=.8))),
              c=(('two sheets (now)', dict(two=True)), ('one, 81, .95 .8', dict(C=81)), ('one, 81, .999 .8', dict(C=81, stay=.999)), ('one, 81, .999 .3', dict(C=81, stay=.999, firm=.3)), ('one, 81, .999 .2 (her ear)', dict(C=81, stay=.999, firm=.2))),
              b=(('two sheets (now)', dict(two=True)), ('one, 81, pales .95', dict(C=81)), ('one, 81, stays .98', dict(C=81, stay=.98)), ('one, 81, stays .99', dict(C=81, stay=.99)), ('one, 81, stays .999', dict(C=81, stay=.999)), ('one, 81, stays all', dict(C=81, stay=1.))))[os.environ.get('SET', 'a')]
    print(f'{N} lives, {H} homes{" (one home all along)" if ONEHOME else ""} of {T} looks, dice {SEED}, named at a touch {NAMED:g}, a thing away {AWAY} looks')
    for nm, kw in S_:
        for w in W: e, c, a = run(w, **kw); print(f'{nm:28s} {w:6s} eye {f(e)} | call {f(c)} | by a picture read backwards {run.pic:.2f}' + (' | called after being away ' + f([np.mean([q for q, k_ in a[j::1]][j:j + max(1, len(a) // 4)]) for j in range(0, max(1, len(a) // 4) * 4, max(1, len(a) // 4))]) if a else ''), flush=True)
