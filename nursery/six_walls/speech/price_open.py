"""price_open.py LIVES HOMES SEED (12-30 11:20 KST, speech): NO COUNTED EYES.  One eye with openings: A = R' diag(g) R.  R (8 by 8, slow, links) : which directions of a look are opened and closed together ; g (8 numbers, quick, a mood) : how far each is open now.  At birth g = 1 everywhere and the eye changes nothing, whatever R is.
Both are moved by the one law (what she guessed wrong, laid back through the quick sheet): dg = q p, dR = (g p) b' + (g q) x', p = R x, q = R b.
Worlds: the meaning (which four of the eight directions are the kind) changes at every SW homes, untold.  `two`: back and forth between two halves ; `four of eight`: any four of eight directions, never one that was met before ; `planes`: two of four planes, six meanings, none twice before all were met ; `new`: a wholly new turning each time, nothing shared.  The directions themselves are turned for every life (TURN), so that raw numbers mean nothing.
Read: share of SAME among SAME and LIKE at the door (chance .50) after ONE home and after TWO homes of the new meaning, by the number of the turn."""
import sys, os, itertools, numpy as np; N, H, SEED = (int(x) for x in sys.argv[1:4]); KT, i = 6, np.arange(N); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def run(world, way, eta=.1, er=.03, floor=.1, SW=4, T=64, firm=.8, stay=.95, turn=True, KE=1, lam=.95, mar=1.05, wide=0., GI=8, eg=False, wrong=0., back1=0.):
    r = np.random.RandomState(SEED); out = []; Q = np.linalg.qr(r.randn(N, 8, 8))[0] if turn else np.repeat(np.eye(8)[None], N, 0); NT = H // SW
    if world == 'two': order = np.array([[[0, 1, 2, 3], [4, 5, 6, 7]][t % 2] for t in range(NT)])[None].repeat(N, 0)
    elif world == 'planes': C = np.array([[2 * a, 2 * a + 1, 2 * b, 2 * b + 1] for a, b in itertools.combinations(range(4), 2)]); order = np.stack([np.concatenate([C[r.permutation(6)] for _ in range(NT // 6 + 1)])[:NT] for _ in range(N)])
    elif world == 'four of eight': C = np.array(list(itertools.combinations(range(8), 4))); order = np.stack([C[r.permutation(70)[:NT]] for _ in range(N)])
    else: order = np.tile(np.arange(4), (N, NT, 1))
    Qn = np.linalg.qr(r.randn(N, NT, 8, 8))[0] if world == 'new' else None
    A = np.tile(np.eye(8), (N, KE, 1, 1)); Lr = np.zeros((N, KE)); hot = np.zeros(N, int); R = np.tile(np.eye(8), (N, 1, 1)); g = np.ones((N, 8)); S = np.zeros((N, KE, 9, 8))
    def apart():
        o = np.zeros((N, 0, 4))
        for _ in range(KT): c = un(r.randn(N, 60, 4)); w = np.einsum('nkd,nmd->nkm', c, o).max(2) if o.shape[1] else np.zeros((N, 60)) - 1; j = np.where((w < .5).any(1), (w < .5).argmax(1), w.argmin(1)); o = np.concatenate([o, c[i, j][:, None]], 1)
        return o
    st = [None, None]
    def turn_to(t): rel = order[:, t]; rest = np.array([[d for d in range(8) if d not in set(a)] for a in rel]); st[0] = np.concatenate([rel, rest], 1); st[1] = Qn[:, t] if Qn is not None else Q
    def paint(k, o): v = np.concatenate([k, o], -1); x = np.zeros_like(v); idx = st[0] if v.ndim == 2 else np.broadcast_to(st[0][:, None], v.shape); np.put_along_axis(x, idx, v, -1); x = un(un(x) + .15 * r.randn(*x.shape) / 8 ** .5); return np.einsum('nij,n...j->n...i', st[1], x)
    def see(x): return un(np.einsum('nij,n...j->n...i', A[i, hot], x)) if way != 'open' else un(np.einsum('nji,n...j->n...i', R, (g if x.ndim == 2 else g[:, None]) * np.einsum('nij,n...j->n...i', R, x)))
    def exam():
        k, o = (lambda v: v[:, :3])(apart()), (lambda v: v[:, :3])(apart()); e = see(paint(k[:, 0], o[:, 0])); a, b = (e * see(paint(k[:, 0], o[:, 1]))).sum(1), (e * see(paint(k[:, 1], o[:, 0]))).sum(1); return (a > b).mean()
    for h in range(H):
        if h % SW == 0: turn_to(h // SW)
        k, o = apart(), apart(); c = un(r.randn(N, KT, 8)); food = r.randint(0, KT, N); left = np.zeros(N, int); tab = seen = None
        for t in range(T):
            new = left <= 0; pm = r.rand(N, KT).argsort(1); P6 = paint(k, o[i[:, None], pm]); t6 = r.rand(N, KT).argsort(1)[:, :3]; tab = t6 if tab is None else np.where(new[:, None], t6, tab); s3 = P6[i[:, None], tab]; seen = s3 if seen is None else np.where(new[:, None, None], s3, seen); left = np.where(new, r.randint(2, 7, N), left) - 1
            a = r.randint(0, 3, N); at = tab[i, a]; x = seen[i, a]; fed = (at == food).astype(float); w_ = np.where(r.rand(N) < wrong, r.randint(0, KT, N), at); y = np.concatenate([un(c[i, w_] + .3 * r.randn(N, 8) / 8 ** .5), 1.4 * fed[:, None]], 1)
            if way == 'open':
                p = np.einsum('nij,nj->ni', R, x); gp = g * p; z = un(np.einsum('nji,nj->ni', R, gp)); err = y - np.einsum('nqd,nd->nq', S[:, 0], z); b = np.einsum('nqd,nq->nd', S[:, 0], err); b -= z * (z * b).sum(1, keepdims=True); q = np.einsum('nij,nj->ni', R, b)
                if er > 0: R = R + er * ((g * p)[:, :, None] * b[:, None] + (g * q)[:, :, None] * x[:, None]); R = 1.5 * R - .5 * R @ R.transpose(0, 2, 1) @ R; R = 1.5 * R - .5 * R @ R.transpose(0, 2, 1) @ R
                g = g * np.exp(eta * q * p * 3) if eg else g + eta * q * p; g = g + back1 * (1 - g); g = np.maximum(g, floor); g = g * 8 ** .5 / np.linalg.norm(g, axis=1, keepdims=True); k_ = un(z + wide * x) if wide else z; S[:, 0] = stay * S[:, 0] + firm * err[:, :, None] * k_[:, None]
            else:
                z = un(np.einsum('nkij,nj->nki', A, x)); err = y[:, None] - np.einsum('nkqd,nkd->nkq', S, z); Lr = lam * Lr + (1 - lam) * (err ** 2).sum(2); hot = np.where(Lr[i, hot] <= Lr.min(1) * mar, hot, Lr.argmin(1)); back = np.einsum('nkqd,nkq->nkd', S, err); back -= z * (z * back).sum(2, keepdims=True); do = np.zeros((N, KE)); do[i, hot] = 1; A = A + eta * do[:, :, None, None] * back[..., None] * x[:, None, None]; A *= 8 ** .5 / np.linalg.norm(A, axis=(2, 3), keepdims=True); S = stay * S + firm * err[..., None] * z[:, :, None]
            go = (fed > 0) & (r.rand(N) < .25); q_ = r.rand(N, KT); q_[i[:, None], tab] = -1; food = np.where(go, q_.argmax(1), food)
        out.append(np.mean([exam() for _ in range(GI)]))
    return np.array(out)
f = lambda v: ' '.join('%.2f' % x for x in v)
if __name__ == '__main__':
    SW = int(os.environ.get('SW', 4)); W = os.environ.get('WORLDS', 'two|four of eight|new').split('|')
    for nm, kw in (('one eye, step .1', dict(way='one', eta=.1)), ('one eye, step .3', dict(way='one', eta=.3)), ('three eyes by trust', dict(way='one', eta=.1, KE=3)), ('open, R still', dict(way='open', eta=.3, er=0)), ('open .3, R .03', dict(way='open', eta=.3, er=.03)), ('open 1, R .03', dict(way='open', eta=1., er=.03)), ('open 1, R .1', dict(way='open', eta=1., er=.1))):
        for w in W: z = run(w, SW=SW, **kw); print(f'{nm:22s} {w:14s} after one home {f(z[0::SW])} | after two {f(z[1::SW])} | last {f(z[SW - 1::SW])}', flush=True)
