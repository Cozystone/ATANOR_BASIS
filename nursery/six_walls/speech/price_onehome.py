"""price_lesson2.py LIVES HOMES SEED (12-30 10:28, speech): price_lesson.py with the plainest make of the lesson: one eye A (8 by 8, all she sees passes through it ; at birth it changes nothing) kept from home to home, and one quick sheet a home, key -> what it is called and what it feels like, written wholly at one touch.
At a touch she guesses with the sheet ; what came less what she guessed is written into the sheet at once, and laid back through the sheet upon the eye, a little: A += eta (sheet' error) look' ; the eye keeps its size.  No word about halves, and no directions given beforehand (the eight numbers may be turned: TURN)."""
import sys, numpy as np; N, H, SEED = (int(x) for x in sys.argv[1:4]); KT, i = 6, np.arange(N); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def run(teach, eta, firm=.8, T=64, haz=.25, turn=False, stay=1., moves=True, wipe=True, AT=(0, 1, 2, 3, 5, 8, 12, 16, 24, 32)):
    r = np.random.RandomState(SEED); out = []; HELD = np.stack([np.linalg.qr(r.randn(4, 4))[0].T for _ in range(2)]); A = np.repeat(np.eye(8)[None], N, 0); Q = np.linalg.qr(r.randn(N, 8, 8))[0] if turn else A.copy(); inst = []
    def apart():
        o = np.zeros((N, 0, 4))
        for _ in range(KT): c = un(r.randn(N, 60, 4)); w = np.einsum('nkd,nmd->nkm', c, o).max(2) if o.shape[1] else np.zeros((N, 60)) - 1; j = np.where((w < .5).any(1), (w < .5).argmax(1), w.argmin(1)); o = np.concatenate([o, c[i, j][:, None]], 1)
        return o
    def paint(k, o): x = un(un(np.concatenate([o, k], -1)) + .15 * r.randn(*k.shape[:-1], 8) / 8 ** .5); return np.einsum('nij,n...j->n...i', Q, x)      # the kind is the last half
    see = lambda x: un(np.einsum('nij,n...j->n...i', A, x))
    def exam():
        j1, j2 = r.rand(N, 4).argsort(1), r.rand(N, 4).argsort(1); q = lambda h_, j: un(HELD[h_][j[:, :3]] + .1 * r.randn(N, 3, 4) / 2); k, o = q(1, j1), q(0, j2); e = see(paint(k[:, 0], o[:, 0])); a, b = (e * see(paint(k[:, 0], o[:, 1]))).sum(1), (e * see(paint(k[:, 1], o[:, 0]))).sum(1); return (a > b).mean()
    for h in range(H + 1):
        if h in AT: out.append((h, np.mean([exam() for _ in range(12)])))
        if h == H: break
        k, o, c = (apart(), apart(), un(r.randn(N, KT, 8))) if moves or h == 0 else (k0, o0, c); k0, o0 = k, o; food = r.randint(0, KT, N) if moves or h == 0 else food; S = np.zeros((N, 9, 8)) if wipe or h == 0 else S; left = np.zeros(N, int); tab = seen = None
        for t in range(T):
            if h == 0 and t in (0, 8, 16, 32, 63): inst.append((t, np.mean([exam() for _ in range(12)])))
            new = left <= 0; P6 = paint(k, o[i[:, None], r.rand(N, KT).argsort(1)]); t6 = r.rand(N, KT).argsort(1)[:, :3]; tab = t6 if tab is None else np.where(new[:, None], t6, tab); s3 = P6[i[:, None], tab]; seen = s3 if seen is None else np.where(new[:, None, None], s3, seen); left = np.where(new, r.randint(2, 7, N), left) - 1
            a = r.randint(0, 3, N); at = tab[i, a]; x = seen[i, a]; fed = (at == food).astype(float); w_ = at if teach.startswith('name') else r.randint(0, KT, N); y = np.concatenate([un(c[i, w_] + .3 * r.randn(N, 8) / 8 ** .5) * ('name' in teach or 'any' in teach), 1.4 * fed[:, None] * ('taste' in teach)], 1)
            z = see(x); err = y - np.einsum('nqd,nd->nq', S, z); back = np.einsum('nqd,nq->nd', S, err); back -= z * (z * back).sum(1, keepdims=True); A = A + eta * back[:, :, None] * x[:, None]; A *= 8 ** .5 / np.linalg.norm(A, axis=(1, 2), keepdims=True); S = stay * S + firm * err[:, :, None] * z[:, None]
            go = (fed > 0) & (r.rand(N) < haz); q = r.rand(N, KT); q[i[:, None], tab] = -1; food = np.where(go, q.argmax(1), food)
    return out, inst
for teach in ('name taste', 'taste'):
    for nm, mv, wp, st in (('moves house', True, True, 1.), ('one home, memory goes on', False, False, 1.), ('one home, sheet fades .95', False, False, .95), ('one home, emptied as movers', False, True, 1.)): z, q = run(teach, .1, moves=mv, wipe=wp, stay=st); print(f'{teach:11s} {nm:28s} | new values, after 64 looks x ' + ' '.join('%d:%.2f' % x for x in z), flush=True)
