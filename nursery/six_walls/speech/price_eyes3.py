"""price_lesson2.py LIVES HOMES SEED (12-30 10:28, speech): price_lesson.py with the plainest make of the lesson: one eye A (8 by 8, all she sees passes through it ; at birth it changes nothing) kept from home to home, and one quick sheet a home, key -> what it is called and what it feels like, written wholly at one touch.
At a touch she guesses with the sheet ; what came less what she guessed is written into the sheet at once, and laid back through the sheet upon the eye, a little: A += eta (sheet' error) look' ; the eye keeps its size.  No word about halves, and no directions given beforehand (the eight numbers may be turned: TURN)."""
import sys, numpy as np; N, H, SEED = (int(x) for x in sys.argv[1:4]); KT, i = 6, np.arange(N); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def run(teach, eta, firm=.8, T=64, haz=.25, turn=False, tw=1.4, stay=.95, swap=0, kap=0., wrong=0., GI=8, AT=None, KE=1, lam=.95, keepborn=False, mar=1.02, norm=False, two=True):
    r = np.random.RandomState(SEED); out = []; HELD = np.stack([np.linalg.qr(r.randn(4, 4))[0].T for _ in range(2)]); A = np.tile(np.eye(8), (N, KE, 1, 1)); Lr = np.zeros((N, KE)); Ln = np.zeros((N, KE)); hot = np.zeros(N, int); hon = np.zeros(N, int); tm, tv = np.full(N, .2), np.full(N, .16); Q = np.linalg.qr(r.randn(N, 8, 8))[0] if turn else np.repeat(np.eye(8)[None], N, 0); inst = []; e_ = np.full(N, eta); Gm = np.zeros((N, 8, 8)); ET = []; side = 1; AT = AT or range(H + 1)
    def apart():
        o = np.zeros((N, 0, 4))
        for _ in range(KT): c = un(r.randn(N, 60, 4)); w = np.einsum('nkd,nmd->nkm', c, o).max(2) if o.shape[1] else np.zeros((N, 60)) - 1; j = np.where((w < .5).any(1), (w < .5).argmax(1), w.argmin(1)); o = np.concatenate([o, c[i, j][:, None]], 1)
        return o
    def paint(k, o): x = un(un(np.concatenate([o, k] if side else [k, o], -1)) + .15 * r.randn(*k.shape[:-1], 8) / 8 ** .5); return np.einsum('nij,n...j->n...i', Q, x)
    see = lambda x: un(np.einsum('nij,n...j->n...i', A[i, hot], x))
    def exam():
        j1, j2 = r.rand(N, 4).argsort(1), r.rand(N, 4).argsort(1); q = lambda h, j: un(HELD[h][j[:, :3]] + .1 * r.randn(N, 3, 4) / 2); k, o = q(1, j1), q(0, j2); e = see(paint(k[:, 0], o[:, 0])); a, b = (e * see(paint(k[:, 0], o[:, 1]))).sum(1), (e * see(paint(k[:, 1], o[:, 0]))).sum(1); return (a > b).mean()
    for h in range(H + 1):
        ET.append(float((hot != 0).mean()))
        if h in AT: out.append((h, np.mean([exam() for _ in range(GI)])))
        side = side if not swap else 1 - (h // swap) % 2
        if h == H: break
        k, o = apart(), apart(); c = un(r.randn(N, KT, 8)); food = r.randint(0, KT, N); S = np.zeros((N, KE, 9, 8)) if h == 0 else S; left = np.zeros(N, int); tab = seen = None
        for t in range(T):
            new = left <= 0; pm = r.rand(N, KT).argsort(1); P6 = paint(k, o[i[:, None], pm]); O6 = pm if t == 0 else np.where(new[:, None], pm, O6); t6 = r.rand(N, KT).argsort(1)[:, :3]; tab = t6 if tab is None else np.where(new[:, None], t6, tab); s3 = P6[i[:, None], tab]; seen = s3 if seen is None else np.where(new[:, None, None], s3, seen); left = np.where(new, r.randint(2, 7, N), left) - 1
            a = r.randint(0, 3, N); at = tab[i, a]; x = seen[i, a]; fed = (at == food).astype(float); w_ = np.where(r.rand(N) < wrong, r.randint(0, KT, N), O6[i, at] if teach.startswith('name cross') else at) if teach.startswith('name') else O6[i, at] if teach.startswith('cross') else r.randint(0, KT, N); y = np.concatenate([un(c[i, w_] + .3 * r.randn(N, 8) / 8 ** .5) * ('name' in teach or 'any' in teach or 'cross' in teach), tw * fed[:, None] * ('taste' in teach)], 1)
            dm = fed - tm; tm = tm + .02 * dm; tv = tv + .02 * (dm * dm - tv); y = np.concatenate([y[:, :8], (fed / np.sqrt(np.maximum(tv, .02)))[:, None]], 1) if norm else y; z = un(np.einsum('nkij,nj->nki', A, x)); err = y[:, None] - np.einsum('nkqd,nkd->nkq', S, z); en, et_ = (err[..., :8] ** 2).sum(2), err[..., 8] ** 2; Ln = lam * Ln + (1 - lam) * en; Lr = lam * Lr + (1 - lam) * (et_ if two else et_ + en); hot = np.where(Lr[i, hot] <= Lr.min(1) * mar, hot, Lr.argmin(1)); hon = np.where(Ln[i, hon] <= Ln.min(1) * mar, hon, Ln.argmin(1)) if two else hot; dn, dt = np.zeros((N, KE, 1)), np.zeros((N, KE, 1)); dn[i, hon] = 1; dt[i, hot] = 1; back = np.einsum('nkqd,nkq->nkd', S, err * np.concatenate([np.repeat(dn, 8, 2), dt], 2)); back -= z * (z * back).sum(2, keepdims=True); do = np.ones((N, KE)); A = A + eta * do[:, :, None, None] * back[..., None] * x[:, None, None]; A *= 8 ** .5 / np.linalg.norm(A, axis=(2, 3), keepdims=True); S = stay * S + firm * err[..., None] * z[:, :, None]
            go = (fed > 0) & (r.rand(N) < haz); q = r.rand(N, KT); q[i[:, None], tab] = -1; food = np.where(go, q.argmax(1), food)
    return [x[1] for x in out], ET
f = lambda v: ' '.join('%.2f' % x for x in v)
for eta, KE, lam, mar, two, norm in ((.1, 1, .95, 1.02, False, False), (.1, 1, .95, 1.02, False, True), (.1, 3, .95, 1.05, False, True), (.1, 3, .95, 1.05, True, False), (.1, 3, .95, 1.05, True, True), (.1, 3, .98, 1.05, True, True), (.1, 3, .98, 1.1, True, True), (.1, 4, .98, 1.02, True, True)):
    say = []
    for nm, teach, swap, wrong in (('names', 'name taste', 0, 0.), ('cross', 'name cross taste', 0, 0.), ('half wrong', 'name taste', 0, .5), ('turns 8', 'name taste', 8, 0.)):
        z, et = run(teach, eta, swap=swap, wrong=wrong, KE=KE, lam=lam, mar=mar, two=two, norm=norm); z = np.array(z); say.append(f'{nm} {z[1:].mean():.2f}' + (' first home after each turn ' + f([z[q * swap + 1] for q in range(H // swap)]) if swap else f' (homes 1 3 8 {z[1]:.2f} {z[3]:.2f} {z[8]:.2f}, end {z[-6:].mean():.2f}, other eye {et[-1]:.2f})'))
    print(f'eyes {KE} {1 / (1 - lam):.0f} touches, margin {mar:g}, {"each teacher her best eye, she looks with the one that knows the taste" if two else "one trust for all"}, taste by its spread {norm} | ' + ' | '.join(say), flush=True)
