"""price_open.py LIVES HOMES SEED (12-30 11:20 KST, speech): NO COUNTED EYES.  One eye with openings: A = R' diag(g) R.  R (8 by 8, slow, links) : which directions of a look are opened and closed together ; g (8 numbers, quick, a mood) : how far each is open now.  At birth g = 1 everywhere and the eye changes nothing, whatever R is.
Both are moved by the one law (what she guessed wrong, laid back through the quick sheet): dg = q p, dR = (g p) b' + (g q) x', p = R x, q = R b.
Worlds: the meaning (which four of the eight directions are the kind) changes at every SW homes, untold.  `two`: back and forth between two halves ; `four of eight`: any four of eight directions, never one that was met before ; `planes`: two of four planes, six meanings, none twice before all were met ; `new`: a wholly new turning each time, nothing shared.  The directions themselves are turned for every life (TURN), so that raw numbers mean nothing.
Read: share of SAME among SAME and LIKE at the door (chance .50) after ONE home and after TWO homes of the new meaning, by the number of the turn."""
import sys, os, itertools, numpy as np; N, H, SEED = (int(x) for x in sys.argv[1:4]); KT, i = 6, np.arange(N); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def run(world, way, eta=.1, er=.03, floor=.1, SW=4, T=64, firm=.8, stay=.95, turn=True, KE=1, lam=.95, mar=1.05, wide=0., GI=8, eg=False, wrong=0., back1=0., mix=.5, rho=.002, mom=.95, given=False, al=.3, keep=.98, bar=.002, half=False, oracle=False):
    r = np.random.RandomState(SEED); out = []; Q = np.linalg.qr(r.randn(N, 8, 8))[0] if turn else np.repeat(np.eye(8)[None], N, 0); NT = H // SW
    if world == 'two': order = np.array([[[0, 1, 2, 3], [4, 5, 6, 7]][t % 2] for t in range(NT)])[None].repeat(N, 0)
    elif world == 'planes': C = np.array([[2 * a, 2 * a + 1, 2 * b, 2 * b + 1] for a, b in itertools.combinations(range(4), 2)]); order = np.stack([np.concatenate([C[r.permutation(6)] for _ in range(NT // 6 + 1)])[:NT] for _ in range(N)])
    elif world == 'four of eight': C = np.array(list(itertools.combinations(range(8), 4))); order = np.stack([C[r.permutation(70)[:NT]] for _ in range(N)])
    else: order = np.tile(np.arange(4), (N, NT, 1))
    Qn = np.linalg.qr(r.randn(N, NT, 8, 8))[0] if world == 'new' else None
    A = np.tile(np.eye(8), (N, KE, 1, 1)); Lr = np.zeros((N, KE)); hot = np.zeros(N, int); R = np.tile(np.eye(8), (N, 1, 1)); g = np.ones((N, 8)); S = np.zeros((N, KE, 9, 8)); m = np.zeros((N, 64)); M = np.tile(np.eye(64) / 64 * 1e-3, (N, 1, 1)); Ab = np.tile(np.eye(8), (N, 1, 1)); R = Q.transpose(0, 2, 1).copy() if given else R; V = np.zeros((N, 8, 8)); Pn = np.zeros((N, KT, 8)); Pc = np.zeros((N, KT)); I8 = np.eye(8)
    if oracle: v8 = np.einsum('nij,nkj->njik', Q, Q).reshape(N, 8, 64); v8 = v8 - v8.mean(1, keepdims=True); M = np.einsum('njk,njl->nkl', v8, v8)
    def apart():
        o = np.zeros((N, 0, 4))
        for _ in range(KT): c = un(r.randn(N, 60, 4)); w = np.einsum('nkd,nmd->nkm', c, o).max(2) if o.shape[1] else np.zeros((N, 60)) - 1; j = np.where((w < .5).any(1), (w < .5).argmax(1), w.argmin(1)); o = np.concatenate([o, c[i, j][:, None]], 1)
        return o
    st = [None, None]
    def turn_to(t): rel = order[:, t]; rest = np.array([[d for d in range(8) if d not in set(a)] for a in rel]); st[0] = np.concatenate([rel, rest], 1); st[1] = Qn[:, t] if Qn is not None else Q
    def paint(k, o): v = np.concatenate([k, o], -1); x = np.zeros_like(v); idx = st[0] if v.ndim == 2 else np.broadcast_to(st[0][:, None], v.shape); np.put_along_axis(x, idx, v, -1); x = un(un(x) + .15 * r.randn(*x.shape) / 8 ** .5); return np.einsum('nij,n...j->n...i', st[1], x)
    def see(x): return un(np.einsum('nij,n...j->n...i', A[i, hot] + (I8 if half else 0), x)) if way != 'open' else un(np.einsum('nji,n...j->n...i', R, (g if x.ndim == 2 else g[:, None]) * np.einsum('nij,n...j->n...i', R, x)))
    def exam():
        k, o = (lambda v: v[:, :3])(apart()), (lambda v: v[:, :3])(apart()); e = see(paint(k[:, 0], o[:, 0])); a, b = (e * see(paint(k[:, 0], o[:, 1]))).sum(1), (e * see(paint(k[:, 1], o[:, 0]))).sum(1); return (a > b).mean()
    for h in range(H):
        if h % SW == 0: turn_to(h // SW)
        Pn, Pc = np.zeros((N, KT, 8)), np.zeros((N, KT)); k, o = apart(), apart(); c = un(r.randn(N, KT, 8)); food = r.randint(0, KT, N); left = np.zeros(N, int); tab = seen = None
        for t in range(T):
            new = left <= 0; pm = r.rand(N, KT).argsort(1); P6 = paint(k, o[i[:, None], pm]); t6 = r.rand(N, KT).argsort(1)[:, :3]; tab = t6 if tab is None else np.where(new[:, None], t6, tab); s3 = P6[i[:, None], tab]; seen = s3 if seen is None else np.where(new[:, None, None], s3, seen); left = np.where(new, r.randint(2, 7, N), left) - 1
            a = r.randint(0, 3, N); at = tab[i, a]; x = seen[i, a]; fed = (at == food).astype(float); w_ = np.where(r.rand(N) < wrong, r.randint(0, KT, N), at); y = np.concatenate([un(c[i, w_] + .3 * r.randn(N, 8) / 8 ** .5), 1.4 * fed[:, None]], 1)
            if way == 'open':
                p = np.einsum('nij,nj->ni', R, x); gp = g * p; z = un(np.einsum('nji,nj->ni', R, gp)); err = y - np.einsum('nqd,nd->nq', S[:, 0], z); b = np.einsum('nqd,nq->nd', S[:, 0], err); b -= z * (z * b).sum(1, keepdims=True); q = np.einsum('nij,nj->ni', R, b)
                if er > 0: R = R + er * ((g * p)[:, :, None] * b[:, None] + (g * q)[:, :, None] * x[:, None]); R = 1.5 * R - .5 * R @ R.transpose(0, 2, 1) @ R; R = 1.5 * R - .5 * R @ R.transpose(0, 2, 1) @ R
                g = g * np.exp(eta * q * p * 3) if eg else g + eta * q * p; g = g + back1 * (1 - g); g = np.maximum(g, floor); g = g * 8 ** .5 / np.linalg.norm(g, axis=1, keepdims=True); k_ = un(z + wide * x) if wide else z; S[:, 0] = stay * S[:, 0] + firm * err[:, :, None] * k_[:, None]
            elif way in ('plastic', 'drift'):      # she corrects herself faster along the directions along which her eye has had to change before (lessons that agreed ; or how the eye has wandered in this life): one overlaid trace of 64 by 64, no places
                z = un(np.einsum('nij,nj->ni', A[:, 0] + (I8 if half else 0), x)); err = y - np.einsum('nqd,nd->nq', S[:, 0], z); b = np.einsum('nqd,nq->nd', S[:, 0], err); b -= z * (z * b).sum(1, keepdims=True); l = (b[:, :, None] * x[:, None]).reshape(N, 64); m = mom * m + (1 - mom) * l
                if way == 'drift': Ab = Ab + bar * (A[:, 0] - Ab); m = (A[:, 0] - Ab).reshape(N, 64)
                M = M if oracle else (1 - rho) * M + rho * m[:, :, None] * m[:, None]; Mn = M / np.maximum(np.einsum('nkk->n', M), 1e-12)[:, None, None] * 64; d = eta * ((1 - mix) * l + mix * np.einsum('nkj,nj->nk', Mn, l)); A[:, 0] += d.reshape(N, 8, 8); A[:, 0] *= 8 ** .5 / np.linalg.norm(A[:, 0], axis=(1, 2), keepdims=True); S[:, 0] = stay * S[:, 0] + firm * err[:, :, None] * z[:, None]
            elif way == 'differs':      # a ruler: what differs under one name is closed (the ear's first law, 12-30 09:50)
                d = (x - Pn[i, w_]) * (Pc[i, w_] > 0)[:, None]; V = np.where((Pc[i, w_] > 0)[:, None, None], keep * V + d[:, :, None] * d[:, None], V); Pn[i, w_] = np.where((Pc[i, w_] > 0)[:, None], .7 * Pn[i, w_] + .3 * x, x); Pc[i, w_] += 1; v, u = np.linalg.eigh(V); A[:, 0] = np.einsum('nij,nj,nkj->nik', u, al / (al + np.maximum(v, 0)), u)
            else:
                z = un(np.einsum('nkij,nj->nki', A + (I8 if half else 0), x)); err = y[:, None] - np.einsum('nkqd,nkd->nkq', S, z); Lr = lam * Lr + (1 - lam) * (err ** 2).sum(2); hot = np.where(Lr[i, hot] <= Lr.min(1) * mar, hot, Lr.argmin(1)); back = np.einsum('nkqd,nkq->nkd', S, err); back -= z * (z * back).sum(2, keepdims=True); do = np.zeros((N, KE)); do[i, hot] = 1; A = A + eta * do[:, :, None, None] * back[..., None] * x[:, None, None]; A *= 8 ** .5 / np.linalg.norm(A, axis=(2, 3), keepdims=True); S = stay * S + firm * err[..., None] * z[:, :, None]
            go = (fed > 0) & (r.rand(N) < .25); q_ = r.rand(N, KT); q_[i[:, None], tab] = -1; food = np.where(go, q_.argmax(1), food)
        out.append(np.mean([exam() for _ in range(GI)]))
    return np.array(out)
f = lambda v: ' '.join('%.2f' % x for x in v)
if __name__ == '__main__':
    SW = int(os.environ.get('SW', 4)); W = os.environ.get('WORLDS', 'two|four of eight|new').split('|')
    S_ = dict(a=(('one eye .1', dict(way='one', eta=.1)), ('one eye .3', dict(way='one', eta=.3)), ('one eye .3 half', dict(way='one', eta=.3, half=True)), ('ruler: differs', dict(way='differs')), ('ruler: differs, short', dict(way='differs', keep=.9)), ('skeleton given, g 1', dict(way='open', eta=1., er=0, given=True)), ('skeleton given, g 3', dict(way='open', eta=3., er=0, given=True))),
              b=(('plastic .1 half', dict(way='plastic', eta=.1, mix=.5)), ('plastic .1 nearly all', dict(way='plastic', eta=.1, mix=.9)), ('plastic .3 half', dict(way='plastic', eta=.3, mix=.5)), ('drift .1 half', dict(way='drift', eta=.1, mix=.5)), ('drift .1 nearly all', dict(way='drift', eta=.1, mix=.9)), ('drift .3 half', dict(way='drift', eta=.3, mix=.5)), ('drift .3 nearly all', dict(way='drift', eta=.3, mix=.9))),
              d=(('one eye .3', dict(way='one', eta=.3)), ('drift .1 half slow', dict(way='drift', eta=.1, mix=.5, rho=.0004, bar=.0004)), ('drift .3 half slow', dict(way='drift', eta=.3, mix=.5, rho=.0004, bar=.0004)), ('drift .3 .7 slow', dict(way='drift', eta=.3, mix=.7, rho=.0004, bar=.0004)), ('skeleton given, g 1', dict(way='open', eta=1., er=0, given=True))),
              e=(('oracle .1 .5', dict(way='drift', eta=.1, mix=.5, oracle=True)), ('oracle .1 .9', dict(way='drift', eta=.1, mix=.9, oracle=True)), ('oracle .1 all', dict(way='drift', eta=.1, mix=1., oracle=True)), ('oracle .3 .9', dict(way='drift', eta=.3, mix=.9, oracle=True)), ('oracle .03 .9', dict(way='drift', eta=.03, mix=.9, oracle=True))),
              f=(('lessons 50 touches .1 .9', dict(way='plastic', eta=.1, mix=.9, rho=.0004, mom=.98)), ('lessons 100 touches .1 .9', dict(way='plastic', eta=.1, mix=.9, rho=.0004, mom=.99)), ('lessons 200 touches .1 .9', dict(way='plastic', eta=.1, mix=.9, rho=.0004, mom=.995)), ('lessons 100 touches .3 .9', dict(way='plastic', eta=.3, mix=.9, rho=.0004, mom=.99))),
              c=(('one eye .1 half', dict(way='one', eta=.1, half=True)), ('one eye .3 half', dict(way='one', eta=.3, half=True)), ('one eye .6 half', dict(way='one', eta=.6, half=True))))[os.environ.get('SET', 'a')]
    for nm, kw in S_:
        for w in W: z = run(w, SW=SW, **kw); print(f'{nm:22s} {w:14s} after one home {f(z[0::SW])} | after two {f(z[1::SW])} | last {f(z[SW - 1::SW])}' + (' || after one home, by quarters of the life ' + f([z[0::SW][q:q + H // SW // 4].mean() for q in range(0, H // SW // 4 * 4, H // SW // 4)]) + ', after two ' + f([z[1::SW][q:q + H // SW // 4].mean() for q in range(0, H // SW // 4 * 4, H // SW // 4)])), flush=True)
