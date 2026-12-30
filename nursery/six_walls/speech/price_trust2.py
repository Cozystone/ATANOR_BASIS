"""price_lesson2.py LIVES HOMES SEED (12-30 10:28, speech): price_lesson.py with the plainest make of the lesson: one eye A (8 by 8, all she sees passes through it ; at birth it changes nothing) kept from home to home, and one quick sheet a home, key -> what it is called and what it feels like, written wholly at one touch.
At a touch she guesses with the sheet ; what came less what she guessed is written into the sheet at once, and laid back through the sheet upon the eye, a little: A += eta (sheet' error) look' ; the eye keeps its size.  No word about halves, and no directions given beforehand (the eight numbers may be turned: TURN)."""
import sys, numpy as np; N, H, SEED = (int(x) for x in sys.argv[1:4]); KT, i = 6, np.arange(N); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def run(teach, eta, firm=.8, T=64, haz=.25, turn=False, tw=1.4, stay=.95, trust=False, norm=False, g0=1., tq=.8, AT0=None, AT=(0, 1, 2, 3, 5, 8, 12, 16, 20, 30)):
    r = np.random.RandomState(SEED); out = []; HELD = np.stack([np.linalg.qr(r.randn(4, 4))[0].T for _ in range(2)]); A = np.repeat(np.eye(8)[None], N, 0); Q = np.linalg.qr(r.randn(N, 8, 8))[0] if turn else A.copy(); inst = []; tr = np.full(N, g0); cv_, vg, mg = np.full(N, .05), np.full(N, .05), np.full(N, .2); tm, tv = np.full(N, .2), np.full(N, .16); sw = 10 ** 6; TR = []
    def apart():
        o = np.zeros((N, 0, 4))
        for _ in range(KT): c = un(r.randn(N, 60, 4)); w = np.einsum('nkd,nmd->nkm', c, o).max(2) if o.shape[1] else np.zeros((N, 60)) - 1; j = np.where((w < .5).any(1), (w < .5).argmax(1), w.argmin(1)); o = np.concatenate([o, c[i, j][:, None]], 1)
        return o
    def paint(k, o): x = un(un(np.concatenate([o, k], -1)) + .15 * r.randn(*k.shape[:-1], 8) / 8 ** .5); return np.einsum('nij,n...j->n...i', Q, x)      # the kind is the last half
    see = lambda x: un(np.einsum('nij,n...j->n...i', A, x))
    def exam():
        j1, j2 = r.rand(N, 4).argsort(1), r.rand(N, 4).argsort(1); q = lambda h, j: un(HELD[h][j[:, :3]] + .1 * r.randn(N, 3, 4) / 2); k, o = q(1, j1), q(0, j2); e = see(paint(k[:, 0], o[:, 0])); a, b = (e * see(paint(k[:, 0], o[:, 1]))).sum(1), (e * see(paint(k[:, 1], o[:, 0]))).sum(1); return (a > b).mean()
    for h in range(H + 1):
        if h in AT: out.append((h, np.mean([exam() for _ in range(12)])))
        if h == H: break
        TR.append(np.clip(tr, 0, 1).mean()); k, o = apart(), apart(); c = un(r.randn(N, KT, 8)); food = r.randint(0, KT, N); S = np.zeros((N, 9, 8)); Tn = np.zeros((N, 8)); left = np.zeros(N, int); tab = seen = None
        for t in range(T):
            if h == 0 and t in (0, 8, 16, 32, 63): inst.append((t, np.mean([exam() for _ in range(12)])))
            new = left <= 0; pm = r.rand(N, KT).argsort(1); P6 = paint(k, o[i[:, None], pm]); O6 = pm if t == 0 else np.where(new[:, None], pm, O6); t6 = r.rand(N, KT).argsort(1)[:, :3]; tab = t6 if tab is None else np.where(new[:, None], t6, tab); s3 = P6[i[:, None], tab]; seen = s3 if seen is None else np.where(new[:, None, None], s3, seen); left = np.where(new, r.randint(2, 7, N), left) - 1
            a = r.randint(0, 3, N); at = tab[i, a]; x = seen[i, a]; fed = (at == food).astype(float); w_ = at if teach.startswith('name') else O6[i, at] if teach.startswith('cross') else np.where(r.rand(N) < 1 / 3, r.randint(0, KT, N), at) if teach.startswith('third') else r.randint(0, KT, N); y = np.concatenate([un(c[i, w_] + .3 * r.randn(N, 8) / 8 ** .5) * ('name' in teach or 'any' in teach or 'cross' in teach or 'third' in teach), tw * fed[:, None] * ('taste' in teach)], 1)
            nm = un(y[:, :8]); gs = (Tn * nm).sum(1); hd = np.abs(y[:, :8]).sum(1) > 0; dg = gs - mg; mg = np.where(hd, mg + .02 * dg, mg); cv_ = np.where(hd, cv_ + .02 * ((fed - tm) * dg - cv_), cv_); vg = np.where(hd, vg + .02 * (dg * dg - vg), vg); tr = cv_ / (vg + .01); Tn = .97 * Tn + tq * (fed - gs)[:, None] * nm; dm = fed - tm; tm = tm + .02 * dm; tv = tv + .02 * (dm * dm - tv); y = np.concatenate([y[:, :8] * (np.clip(tr, 0, 1)[:, None] ** .5 if trust else 1), (fed / np.sqrt(np.maximum(tv, .02)) if norm else tw * fed)[:, None] * ('taste' in teach)], 1); z = see(x); err = y - np.einsum('nqd,nd->nq', S, z); back = np.einsum('nqd,nq->nd', S, err); back -= z * (z * back).sum(1, keepdims=True); A = A + eta * back[:, :, None] * x[:, None]; A *= 8 ** .5 / np.linalg.norm(A, axis=(1, 2), keepdims=True); S = stay * S + firm * err[:, :, None] * z[:, None]
            go = (fed > 0) & (r.rand(N) < haz); q = r.rand(N, KT); q[i[:, None], tab] = -1; food = np.where(go, q.argmax(1), food)
    return out, [TR[q] for q in (1, 3, 8, 16, min(H, 30) - 1) if q < len(TR)]
for teach in ('name taste', 'third taste', 'cross taste', 'any taste'):
    for tq in (.8, .4): z, q = run(teach, .1, trust=True, norm=True, tq=tq); print(f'{teach:11s} worth of a name = slope, written at {tq} | homes ' + ' '.join('%d:%.2f' % x for x in z) + ' | worth ' + ' '.join('%.2f' % x for x in q), flush=True)
