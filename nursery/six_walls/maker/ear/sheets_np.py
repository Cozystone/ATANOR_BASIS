"""seat maker, 12-30 06:42: which ONE sheet gathers rough voices best?  numpy only, no brain: 400 lives of 64 looks, three things out of one film scene (never met), 17 words and 60 people never met; at .6 of the looks a thing is touched (what feeds .6, the two others .2 each; which one feeds turns every 21 looks), at the next look somebody says its name; from look 12 on a call now and then.  Asked: of the three in view, is the one whose own sound goes best with the call the called one?"""
import numpy as np, time; H = 'WORK/maker/'; t0 = time.time(); r = np.random.default_rng(7); N, T, VIS = 400, 64, 3; ix = np.arange(N)
q = np.load(H + 'ear/voices_one.npz'); ln = np.load(H + 'ear/one_ear.npz'); ok = q['ok'] & np.isin(q['who'], q['exam_people']); rows = [np.where((q['word'] == w) & ok)[0] for w in q['exam_words']]; Z8 = 1.4 * q['z']; X = q['shape'] - ln['mean']; X = 1.4 * X / np.linalg.norm(X, axis=1, keepdims=True)
e = np.load(H + 'eye/codes_e2_eye_t21.pt.npz'); FZ, FL = e['z'].astype(np.float32), e['l'].astype(int); GOOD = np.where(FL.min(1) >= 12)[0]; n1 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01)
two = lambda x: (n1(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1); cube = lambda x: (two(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1); line = lambda x: np.concatenate([n1(x), np.ones_like(x[..., :1]) * .5], -1)
class One:
    def __init__(s, name, cells=two, step=.2, centre=False, lam=None, keep=.999, D=8, off=False, count=False, both=False): s.__dict__.update(name=name, cells=cells, step=step, centre=centre, lam=lam, kp=keep, D=D, off=off, count=count, both=both); c = cells(np.zeros((1, 8), np.float32)).shape[1]; s.Q = np.zeros((N, D, c), np.float32); s.P = np.tile(np.eye(c, dtype=np.float32) / lam, (N, 1, 1)) if lam else None; s.c = np.zeros((N, c), np.float32); s.R = np.zeros((N, c, c), np.float32) if both else None
    def key(s, x, view): return s.cells((x - view.mean(1) if x.ndim == 2 else x - view.mean(1, keepdims=True)) if s.centre else x)
    def write(s, felt, before, snd, on):
        u = s.key(felt, before) * on[:, None]; err = snd - (s.Q @ u[..., None])[..., 0]
        if s.lam: Pu = (s.P @ u[..., None])[..., 0]; k = Pu / (1 + (u * Pu).sum(1, keepdims=True)); s.P -= k[:, :, None] * Pu[:, None]
        elif s.count: k = u / np.clip(1 + (s.c * u).sum(1, keepdims=True), 1, 10); s.c = s.c * s.kp + u
        else: k = s.step * u
        s.Q = s.Q * s.kp + err[:, :, None] * (k * on[:, None])[:, None]
    def ask(s, look, snd):
        own = np.einsum('ndc,nkc->nkd', s.Q, s.key(look, look)); has = np.linalg.norm(own, axis=2) > .05
        if s.off: m = (own * has[..., None]).sum(1) / np.maximum(has.sum(1, keepdims=True), 1); own, snd = own - m[:, None], snd - m
        return np.where(has, (n1(own) * n1(snd)[:, None]).sum(2), -.5 if s.off else 0.)
class Sum(One):      # only laid over one another, nothing taken back
    def write(s, felt, before, snd, on): u = s.key(felt, before) * on[:, None]; s.Q = s.Q * s.kp + (snd * on[:, None])[:, :, None] * u[:, None]
LIST = [One('a fifth a hearing (as it is)'), One('a tenth', step=.1), One('a twentieth', step=.05), Sum('only laid over'), One('a fifth, looks less what is common in view', centre=True), One('a tenth, looks less common', centre=True, step=.1), Sum('only laid over, looks less common', centre=True), One('a tenth, names less what is common to the three', step=.1, off=True), One('a tenth, both', step=.1, off=True, centre=True), One('three looks multiplied, a fifth', cells=cube), One('three looks multiplied, a tenth', cells=cube, step=.1), One('step falls with the hearings of such a look', count=True), One('the same, looks less common', count=True, centre=True), One('knows what it knows (1)', lam=1.), One('the same (.3)', lam=.3), One('the same (3)', lam=3.), One('the same (1), looks less common', lam=1., centre=True), One('the same, and names less common', lam=1., centre=True, off=True), One('(1), 128 numbers', lam=1., D=128), One('(1), 128 numbers, looks less common', lam=1., D=128, centre=True), One('a tenth, 128 numbers', step=.1, D=128), One('looks as a line, not multiplied, a fifth', cells=line), One('the same, knows what it knows (1)', cells=line, lam=1.)]
hits = np.zeros((len(LIST) + 2, VIS)); asks = np.zeros(VIS); LK = []
for v in range(VIS):
    f = GOOD[r.integers(len(GOOD), size=N)]; end = FL[f].min(1) - 1; at = (r.random(N) * (end + 1)).astype(int); word = r.random((N, len(rows))).argsort(1)[:, :3]; food = r.integers(0, 3, N); P8, P1 = np.zeros((N, 3, 8)), np.zeros((N, 3, 128)); felt, before, met = np.zeros((N, 8), np.float32), None, np.full(N, -1)
    say = lambda w: np.array([rows[a][r.integers(len(rows[a]))] for a in w])
    for t in range(T):
        x = np.abs(at + r.integers(-4, 5, N)); at = np.maximum(np.where(x > end, 2 * end - x, x), 0); base = FZ[f[:, None], np.arange(3)[None], at[:, None]]; o = r.random((N, 3)).argsort(1); look = base[ix[:, None], o]; food = np.where(r.random(N) < 1 / 21, (food + r.integers(1, 3, N)) % 3, food); call = (r.random(N) < .15) & (t >= 12) & (met < 0); hear = np.where(call, food, met); on = met >= 0; rec = say(word[ix, np.maximum(hear, 0)]); s8, s1 = Z8[rec] * (hear >= 0)[:, None], X[rec] * (hear >= 0)[:, None]; LK.append((n1(look[:, 0]) * n1(look[:, 1])).sum(1)) if t % 16 == 0 else None
        for j, s in enumerate(LIST):
            y = s8 if s.D == 8 else s1
            if before is not None: s.write(felt, before, y, on.astype(np.float32))
            hits[j, v] += (call & (o[ix, s.ask(look, y).argmax(1)] == food)).sum()
        for q_, (P, y) in enumerate(((P8, s8), (P1, s1))): c_ = (P / np.maximum(np.linalg.norm(P, axis=2, keepdims=True), 1e-9) * y[:, None]).sum(2); hits[len(LIST) + q_, v] += (call & (c_.argmax(1) == food)).sum(); P[ix[on], met[on]] += y[on]
        asks[v] += call.sum(); g = r.random(N); touch = np.where(g < .36, food, np.where(g < .48, (food + 1) % 3, np.where(g < .6, (food + 2) % 3, -1))); met = np.where(call, -1, touch); felt = np.where((met >= 0)[:, None], base[ix, np.maximum(met, 0)], 0.).astype(np.float32); before = look
print(f'{int(asks.sum())} calls | how alike two things in view look (cosine): median {np.median(np.concatenate(LK)):.2f}, tenth {np.quantile(np.concatenate(LK), .1):.2f}, nine tenths {np.quantile(np.concatenate(LK), .9):.2f} | {time.time() - t0:.0f} s')
for name, h in zip([s.name for s in LIST] + ['mean by one who knows which is which, 8 lines', '   the same, 128 numbers'], hits): print(f'{name:50s} ' + ' '.join(f'{x:.3f}' for x in h / asks) + f'   mean {(h.sum() / asks.sum()):.3f}')
