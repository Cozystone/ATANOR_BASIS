"""price_lesson2.py LIVES HOMES SEED (12-30 10:28, speech): price_lesson.py with the plainest make of the lesson: one eye A (8 by 8, all she sees passes through it ; at birth it changes nothing) kept from home to home, and one quick sheet a home, key -> what it is called and what it feels like, written wholly at one touch.
At a touch she guesses with the sheet ; what came less what she guessed is written into the sheet at once, and laid back through the sheet upon the eye, a little: A += eta (sheet' error) look' ; the eye keeps its size.  No word about halves, and no directions given beforehand (the eight numbers may be turned: TURN)."""
import sys, numpy as np; N, H, SEED = (int(x) for x in sys.argv[1:4]); KT, i = 6, np.arange(N); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def run(teach, eta, firm=.8, T=64, haz=.25, turn=False, tw=1.4, stay=.95, swap=0, kap=0., wrong=0., GI=8, AT=None, KE=1, lam=.95, keepborn=False):
    r = np.random.RandomState(SEED); out = []; HELD = np.stack([np.linalg.qr(r.randn(4, 4))[0].T for _ in range(2)]); A = np.tile(np.eye(8), (N, KE, 1, 1)); Lr = np.zeros((N, KE)); hot = np.zeros(N, int); US = []; Q = np.linalg.qr(r.randn(N, 8, 8))[0] if turn else np.repeat(np.eye(8)[None], N, 0); inst = []; e_ = np.full(N, eta); Gm = np.zeros((N, 8, 8)); ET = []; side = 1; AT = AT or range(H + 1)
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
            a = r.randint(0, 3, N); at = tab[i, a]; x = seen[i, a]; fed = (at == food).astype(float); w_ = np.where(r.rand(N) < wrong, r.randint(0, KT, N), at) if teach.startswith('name') else O6[i, at] if teach.startswith('cross') else r.randint(0, KT, N); y = np.concatenate([un(c[i, w_] + .3 * r.randn(N, 8) / 8 ** .5) * ('name' in teach or 'any' in teach or 'cross' in teach), tw * fed[:, None] * ('taste' in teach)], 1)
            z = un(np.einsum('nkij,nj->nki', A, x)); err = y[:, None] - np.einsum('nkqd,nkd->nkq', S, z); back = np.einsum('nkqd,nkq->nkd', S, err); back -= z * (z * back).sum(2, keepdims=True); Lr = lam * Lr + (1 - lam) * (err ** 2).sum(2); hot = np.where(Lr[i, hot] <= Lr.min(1) * 1.02, hot, Lr.argmin(1)); do = np.zeros((N, KE)); do[i, hot] = 1; do[:, KE - 1] *= 0 if keepborn else 1; A = A + eta * do[:, :, None, None] * back[..., None] * x[:, None, None]; A *= 8 ** .5 / np.linalg.norm(A, axis=(2, 3), keepdims=True); S = stay * S + firm * err[..., None] * z[:, :, None]
            go = (fed > 0) & (r.rand(N) < haz); q = r.rand(N, KT); q[i[:, None], tab] = -1; food = np.where(go, q.argmax(1), food)
    return [x[1] for x in out], ET
f = lambda v: ' '.join('%.2f' % x for x in v)
def show(nm, swap, wrong):
    for eta, KE, kb in ((.1, 1, 0), (.3, 1, 0), (.1, 3, 0), (.3, 3, 0), (.3, 4, 1)):
        z, et = run('name taste', eta, swap=swap, wrong=wrong, KE=KE, keepborn=kb); z = np.array(z); tag = f'{nm} step {eta:g}, eyes {KE}{" (one stays as born)" if kb else ""}'
        if swap: rec = [z[q * swap + 1:(q + 1) * swap + 1] for q in range(H // swap)]; print(f'{tag} | mean {z[1:].mean():.3f} | homes 1 2 3 after each turn: ' + ' | '.join(f(x[:3]) for x in rec) + ' | looks with another eye than the first ' + f(et[::swap]), flush=True)
        else: print(f'{tag} | mean {z[1:].mean():.3f} | homes 1 2 3 5 8 12 16 24 {f(z[[1, 2, 3, 5, 8, 12, 16, 24]])} last eight {z[-8:].mean():.3f} | another eye {f(et[::8])}', flush=True)
show('stands still, true names     ', 0, 0.); show('stands still, half wrong     ', 0, .5); show('turns every 8 homes          ', 8, 0.); show('turns every 3 homes          ', 3, 0.); show('turns every 8, half wrong    ', 8, .5)
