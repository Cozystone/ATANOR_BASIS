"""seat maker, 12-30 07:20: at true tables the ear's sheet points right .56, told which thing is which .74.  Where does the rest go: to touches laid to the wrong place, to places that are no things, to the look of a thing changing?  And what changes the look: the film running on, the thing turning, standing elsewhere, being cut wrongly?"""
import numpy as np, time; H = 'WORK/maker/'; t0 = time.time(); r = np.random.default_rng(5); d = dict(np.load(H + 'hand/diary_pieces_body_g5_29.npz')); V = int(d['visits']); T, N = d['look'].shape[:2]; T1 = T // V; ix = np.arange(N); U = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); n1 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01); two = lambda x: (n1(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1)
look, near, nb, said, lamp, probe, word, e_ = d['look'].astype(np.float32), d['near'], d['nb'], d['said'], d['lamp'] > 0, d['probe'] > 0, d['word'], d['e']; ok_ = np.arange(3)[None, None] < nb[:, :, None]
q = np.load(H + 'ear/voices_one.npz'); ln = np.load(H + 'ear/one_ear.npz'); ok = q['ok'] & np.isin(q['word'], q['exam_words']) & np.isin(q['who'], q['exam_people']); rows = [np.where((q['word'] == w) & ok)[0] for w in np.unique(q['word'][ok])]; X = 1.4 * U(q['shape'] - ln['mean'])
# touches: where the eye saw something change, and what stood there
told = np.zeros(6)
for t in range(1, T):
    if t % T1 == 0: continue
    n_ = (said[t] >= 0) & ~lamp[t]; j = e_[t - 1]; k = np.where(j < 3, near[t - 1][ix, np.minimum(j, 2)], -2); told += [n_.sum(), (n_ & (j == 3)).sum(), (n_ & (j < 3) & (k == said[t])).sum(), (n_ & (j < 3) & (k == -1)).sum(), (n_ & (j < 3) & (k >= 0) & (k != said[t])).sum(), 0]
print('names said after a touch', int(told[0]), '| the eye saw no change', round(told[1] / told[0], 3), '| at the right thing', round(told[2] / told[0], 3), '| at a place that it took for a thing and is none', round(told[3] / told[0], 3), '| at another thing', round(told[4] / told[0], 3))
class One:
    def __init__(s, name, how_w, how_a): s.name, s.w, s.a = name, how_w, how_a
    def birth(s): s.Q = np.zeros((N, 128, 64), np.float32); s.P = np.tile(np.eye(64, dtype=np.float32), (N, 1, 1))
    def write(s, u, snd, on): u = u * on[:, None]; err = snd - (s.Q @ u[..., None])[..., 0]; Pu = (s.P @ u[..., None])[..., 0]; k = Pu / (1 + (u * Pu).sum(1, keepdims=True)); s.P -= k[:, :, None] * Pu[:, None]; s.P += .1 * u[:, :, None] * u[:, None]; s.Q = s.Q + err[:, :, None] * (k * on[:, None])[:, None]
    def ask(s, a, snd): return (n1(np.einsum('ndc,nkc->nkd', s.Q, a)) * n1(snd)[:, None]).sum(2)
two8 = two(look) * ok_[..., None]; first = np.zeros((V, N, 3, 8), np.float32); seen1 = np.zeros((V, N, 3), bool)      # the look of every thing when it was first seen at this table
code = U(r.normal(size=(4, 8))).astype(np.float32); iden = two(code[np.where(near >= 0, near, 3)]) * ok_[..., None]      # told which thing it is; ghosts all alike
mean8 = np.zeros((V, N, 3, 8), np.float32)
for v in range(V):
    for t in range(v * T1, v * T1 + T1):
        for j in range(3): m = ok_[t, :, j] & (near[t, :, j] >= 0); i = ix[m]; k = near[t, m, j]; mean8[v, i, k] += U(look[t, m, j])
mean8 = U(mean8); avg = np.zeros_like(two8)
for v in range(V): s_ = slice(v * T1, v * T1 + T1); avg[s_] = two(np.where((near[s_] >= 0)[..., None], mean8[v][ix[None, :, None], np.maximum(near[s_], 0)], look[s_])) * ok_[s_][..., None]
right_place = np.zeros_like(e_)
LIST = [One('as it is', 'eye', two8), One('told the right place of the touch', 'true', two8), One('told which thing is which, touch as the eye saw it', 'eye', iden), One('told which thing is which, and the touch', 'true', iden), One("each thing always with its own mean look, touch as the eye saw it", 'eye', avg), One('the same, and the touch told', 'true', avg)]
hits, asks, inv, ghost = np.zeros(len(LIST)), 0, 0, np.zeros(len(LIST)); [s.birth() for s in LIST]
for D_ in range(2):
    [s.birth() for s in LIST]
    for t in range(1, T):
        on = said[t] >= 0; s_ = np.maximum(said[t], 0); rec = np.array([rows[word[t][i, s_[i]]][r.integers(len(rows[word[t][i, s_[i]]]))] for i in ix]); s1 = X[rec] * on[:, None]; w = (on & ~lamp[t]).astype(np.float32) * (t % T1 != 0); call = on & lamp[t] & probe[t]; there = np.where(ok_[t], near[t], -2); inv += (call & (there == said[t][:, None]).any(1)).sum(); asks += call.sum(); j = e_[t - 1]; was = np.where(ok_[t - 1], near[t - 1], -2); hit = was == said[t][:, None]; jt = np.where(hit.any(1), hit.argmax(1), 3)
        for a, s in enumerate(LIST):
            jj = j if s.w == 'eye' else jt; h = jj < 3; s.write(np.where(h[:, None], s.a[t - 1][ix, np.minimum(jj, 2)], 0.), s1, w * h); p = (s.ask(s.a[t], s1) + np.where(ok_[t], 0, -9.)).argmax(1); hits[a] += (call & (there[ix, p] == said[t])).sum(); ghost[a] += (call & (there[ix, p] == -1)).sum()
print(f'calls {asks}, the called one in view {inv / asks:.2f}')
for s, h, g_ in zip(LIST, hits, ghost): print(f'{s.name:62s} right {h / asks:.3f} (of those in view {h / inv:.3f}), points at a place that is no thing {g_ / asks:.3f}')
# what changes the look of one thing
Z = np.full((T, N, 3, 8), np.nan, np.float32); C_ = np.full((T, N, 3, 2), np.nan, np.float32)
for j in range(3): t_, i_ = np.where((near[:, :, j] >= 0) & ok_[:, :, j]); Z[t_, i_, near[t_, i_, j]] = U(look[t_, i_, j]); C_[t_, i_, near[t_, i_, j]] = d['XY'][t_, i_, j]
po, fr = d['pushed'], d['frame']; yaw = 2 * np.arctan2(po[..., 6], po[..., 3]); up = 1 - 2 * (po[..., 4] ** 2 + po[..., 5] ** 2)
G = 16; a, b = [slice(v * T1, v * T1 + T1 - G) for v in range(V)], [slice(v * T1 + G, v * T1 + T1) for v in range(V)]; cat = lambda x: np.concatenate([x[s_].reshape(-1, *x.shape[3:]) for s_ in a]), ; f = lambda x: (np.concatenate([x[s_] for s_ in a]).reshape(-1, *x.shape[3:]), np.concatenate([x[s_] for s_ in b]).reshape(-1, *x.shape[3:]))
za, zb = f(Z); c = (za * zb).sum(-1); g = np.isfinite(c); (fa, fb), (ya, yb), (pa, pb), (ua, ub) = f(fr), f(yaw), f(po[..., :2]), f(up); dy = np.abs((yb - ya + np.pi) % (2 * np.pi) - np.pi); df = np.abs(fb - fa); dp = np.linalg.norm(pb - pa, axis=-1); lying = (ua > .95) & (ub > .95)
print('likeness of a thing with itself 16 looks later (median, tenth), by what changed meanwhile:')
for name, x, cut in (('film frames gone by', df, (0, 1, 3, 6, 12, 99)), ('turned by (degrees)', np.degrees(dy), (0, 3, 10, 30, 90, 181)), ('stands elsewhere by (cm)', dp * 100, (0, .5, 2, 5, 10, 99))):
    print(f'  {name:26s} ' + ' | '.join(f'{lo}-{hi}: {np.median(c[m]):.2f} {np.quantile(c[m], .1):.2f} ({m.sum()})' for lo, hi in zip(cut[:-1], cut[1:]) if (m := g & lying & (x >= lo) & (x < hi)).sum() > 20))
print('  still lying flat both times', round(float(lying[g].mean()), 3), 'else', f'{np.median(c[g & ~lying]):.2f}' if (g & ~lying).sum() else '-', f'| all: nothing changed (0-1 frames, under 3 degrees, under half a cm) {np.median(c[g & lying & (df < 2) & (np.degrees(dy) < 3) & (dp < .005)]):.2f} {np.quantile(c[g & lying & (df < 2) & (np.degrees(dy) < 3) & (dp < .005)], .1):.2f} | {time.time() - t0:.0f} s')
