"""price_half.py LIVES SEED (12-30 10:06, speech): what is it worth to know which half is the kind, in the home of rooms/kinds_room.py, visits of 64 looks, every visit another home?   No mind: two notes (what fed her last ; what the word told of).
hands:  whole  a thing is like the note if the whole look is (> .75)     half  the same, but she looks only at the half that is the kind     wrong  only at the other half      told or deaf ; loose: words by lot"""
import sys, numpy as np; N, SEED = int(sys.argv[1]), int(sys.argv[2]); r = np.random.RandomState(SEED); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); KT, i = 6, np.arange(N)
def apart():
    out = np.zeros((N, 0, 4))
    for _ in range(KT): c = un(r.randn(N, 100, 4)); w = np.einsum('nkd,nmd->nkm', c, out).max(2) if out.shape[1] else np.zeros((N, 100)) - 1; j = np.where((w < .5).any(1), (w < .5).argmax(1), w.argmin(1)); out = np.concatenate([out, c[i, j][:, None]], 1)
    return out
def live(hand, ear, haz, T=64, thr=.75):
    k, o = apart(), apart(); see = lambda x: un(x) if hand == 'whole' else un(x[..., :4]) if hand == 'half' else un(x[..., 4:]); paint = lambda: un(un(np.concatenate([k, o[i[:, None], r.rand(N, KT).argsort(1)]], 2)) + .15 * r.randn(N, KT, 8) / 8 ** .5)
    food = r.randint(0, KT, N); tab = r.rand(N, KT).argsort(1)[:, :3]; X6 = paint(); left = r.randint(2, 7, N); fed_ = np.zeros((N, 8)); told = np.zeros((N, 8)); book = np.zeros((N, KT, 8)); store = np.full(N, .5); tell = np.full(N, -1); W = E = 0.
    for t in range(T):
        X = X6[i[:, None], tab]; w = tell if ear != 'loose' else np.where(tell >= 0, r.randint(0, KT, N), -1)
        if ear != 'deaf': on = (w >= 0) & (np.abs(book[i, np.maximum(w, 0)]).sum(1) > 0); told = np.where(on[:, None], book[i, np.maximum(w, 0)], told); fed_ = np.where((tell >= 0)[:, None], 0, fed_) if ear == 'told' else fed_
        fit = lambda note: np.where(np.abs(note).sum(1) > 0, 1., 0.)[:, None] * (see(X) * see(note)[:, None]).sum(2); f1, f2 = fit(told), fit(fed_); a = np.where(f1.max(1) > thr, f1.argmax(1), np.where(f2.max(1) > thr, f2.argmax(1), r.randint(0, 3, N))); at = tab[i, a]; x = X[i, a]; fed = at == food; store = np.clip(store + .3 * fed - .05, .2, 1); W += (1 - (1 - store) ** 2).mean() / T; E += fed.mean() / T
        like = lambda note: (see(x) * see(note)).sum(1) > thr; fed_ = np.where(fed[:, None], x, np.where(like(fed_)[:, None], 0, fed_)); told = np.where(like(told)[:, None], 0, told); nm = at if ear != 'loose' else r.randint(0, KT, N); book[i, nm] = np.where((np.abs(book[i, nm]).sum(1) > 0)[:, None], .8 * book[i, nm] + .2 * x, x)
        go = fed & (r.rand(N) < haz); q = r.rand(N, KT); q[i[:, None], tab] = -1; food = np.where(go, q.argmax(1), food); tell = np.where(go, food, -1); left -= 1; ch = left <= 0; tab = np.where(ch[:, None], r.rand(N, KT).argsort(1)[:, :3], tab); X6 = np.where(ch[:, None, None], paint(), X6); left = np.where(ch, r.randint(2, 7, N), left)
    return W, E
print('visits of 64 looks | whole / meals a look')
for haz in (.125, .25, .5):
    for ear in ('deaf', 'told', 'loose'): print(f'food moves at one meal in {1 / haz:.0f} | {ear:5s} | ' + ' | '.join('%s %.3f %.3f' % (h, *live(h, ear, haz)) for h in ('whole', 'half', 'wrong')), flush=True)
