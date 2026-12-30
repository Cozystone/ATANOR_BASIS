"""price_lesson.py LIVES HOMES SEED (12-30 10:16, speech): HOW MUCH DOES A NAME TEACH THE EYE, AND HOW MUCH DOES A MEAL?   No brain: the barest learner there is, to know what may be hoped for from an evening lesson "what will it be called".
The eye: how much each of the eight numbers of a look counts (u, one set a life, all alike at birth, kept from home to home ; everything else is forgotten at the door).  Memory of this home: every touch as it was.  What is seen calls up what was touched before, by nearness through that eye ; so it foretells a name and a taste.
The lesson: after a touch the eye is moved a little so that the foretelling would have been nearer to what came (one push down the slope of its own error, not a word about halves).   Teachers: name (true), any (names by lot), taste (feeds or not), and together.
Touches are at random and as many for all.  Homes as rooms/kinds_room.py (six kinds, three in view for 2 to 6 looks, the other half dealt anew ; the food moves at one meal in four), 64 looks each, all the same way round.
Read at the door of a new home: a stranger given once, is the one like it in the kind's half nearer than the one like it in the other half ?  chance .50"""
import sys, numpy as np; N, H, SEED = (int(x) for x in sys.argv[1:4]); KT, i = 6, np.arange(N); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def run(teach, eta, B=6., T=64, haz=.25, own=0.):
    r = np.random.RandomState(SEED); u = np.zeros((N, 8)); out = []; HELD = np.stack([np.linalg.qr(r.randn(4, 4))[0].T for _ in range(2)])
    def apart():
        o = np.zeros((N, 0, 4))
        for _ in range(KT): c = un(r.randn(N, 60, 4)); w = np.einsum('nkd,nmd->nkm', c, o).max(2) if o.shape[1] else np.zeros((N, 60)) - 1; j = np.where((w < .5).any(1), (w < .5).argmax(1), w.argmin(1)); o = np.concatenate([o, c[i, j][:, None]], 1)
        return o
    paint = lambda k, o: un(un(np.concatenate([o, k], -1)) + .15 * r.randn(*k.shape[:-1], 8) / 8 ** .5)      # the kind is the last half
    def exam():
        j1, j2 = r.rand(N, 4).argsort(1), r.rand(N, 4).argsort(1); q = lambda h, j: un(HELD[h][j[:, :3]] + .1 * r.randn(N, 3, 4) / 2); k, o = q(1, j1), q(0, j2); e = paint(k[:, 0], o[:, 0]); same, like = paint(k[:, 0], o[:, 1]), paint(k[:, 1], o[:, 0]); w = np.exp(u); d = lambda a: (w * (a - e) ** 2).sum(1); return (d(same) < d(like)).mean()
    for h in range(H + 1):
        if h in (0, 1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90, 120): out.append((h, np.mean([exam() for _ in range(12)]), (np.exp(u[:, 4:]).mean(1) / np.exp(u[:, :4]).mean(1)).mean()))
        if h == H: break
        k, o = apart(), apart(); c = un(r.randn(N, KT, 8)); food = r.randint(0, KT, N); X = np.zeros((N, T, 8)); S = np.zeros((N, T, 8)); Y = np.zeros((N, T)); left = np.zeros(N, int); tab = None; seen = None
        for t in range(T):
            new = left <= 0; P6 = paint(k, o[i[:, None], r.rand(N, KT).argsort(1)]); t6 = r.rand(N, KT).argsort(1)[:, :3]; tab = t6 if tab is None else np.where(new[:, None], t6, tab); s3 = P6[i[:, None], tab]; seen = s3 if seen is None else np.where(new[:, None, None], s3, seen); left = np.where(new, r.randint(2, 7, N), left) - 1
            a = r.randint(0, 3, N); at = tab[i, a]; x = seen[i, a]; fed = (at == food).astype(float); w_ = at if teach.startswith('name') else r.randint(0, KT, N); s = un(c[i, w_] + .3 * r.randn(N, 8) / 8 ** .5)
            if t:
                w = np.exp(u); dx = (X[:, :t] - x[:, None]) ** 2; g = -B * (w[:, None] * dx).sum(2); p = np.exp(g - g.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); G = np.zeros((N, t))
                if 'name' in teach or 'any' in teach: f = np.einsum('nt,ntd->nd', p, S[:, :t]); G += p * np.einsum('ntd,nd->nt', S[:, :t] - f[:, None], f - s)
                if 'taste' in teach: f = (p * Y[:, :t]).sum(1); G += 4. * p * (Y[:, :t] - f[:, None]) * (f - fed)[:, None]      # 4: a meal weighs as much as a word (both have a spread of about one)
                u -= eta * np.einsum('nt,ntd->nd', G, -B * w[:, None] * dx); u -= u.mean(1, keepdims=True)
            X[:, t], S[:, t], Y[:, t] = x, s, fed; go = (fed > 0) & (r.rand(N) < haz); q = r.rand(N, KT); q[i[:, None], tab] = -1; food = np.where(go, q.argmax(1), food)
    return out
for teach in ('name', 'any', 'taste', 'name taste', 'any taste'):
    for eta in (.01, .03, .1): z = run(teach, eta); print(f'{teach:10s} step {eta:4.2f} | homes ' + ' '.join('%d:%.2f' % (a, b) for a, b, _ in z) + ' | the kind\'s half counts %.1f times the other' % z[-1][2], flush=True)
