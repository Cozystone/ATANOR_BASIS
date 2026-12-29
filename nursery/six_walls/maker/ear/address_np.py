"""07:16: other addresses for the names (the second diary, with the pieces of picture): the 64 numbers the eye has before it squeezes a thing into eight, and WHERE the thing stands (things stay where they are).
seat maker, 12-30 07:06: the diary of true tables (hand/diary_*.npz) read without a brain, numpy only.  (1) how alike is one and the same thing from look to look, and two different things (na's question).  (2) which sheet of the ear points right at a call when things are seen with true pictures?  Names are drawn anew: any person never met, DRAWS times over the same lives."""
import numpy as np, sys, time; H = 'WORK/maker/'; t0 = time.time(); r = np.random.default_rng(5); d = dict(np.load(sys.argv[1] if len(sys.argv) > 1 else H + 'hand/diary_pieces_body_g5_29.npz')); V = int(d['visits']); T, N = d['look'].shape[:2]; T1 = T // V; ix = np.arange(N); n1 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01); U = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); qs = lambda x: ' '.join(f'{v:.2f}' for v in np.quantile(x, (.01, .1, .5, .9, .99)))
look, near, nb = d['look'].astype(np.float32), d['near'], d['nb']; Z = np.full((T, N, 3, 8), np.nan, np.float32)      # the code of every thing at every look, where it was seen
for j in range(3): t_, i_ = np.where((near[:, :, j] >= 0) & (j < nb)); Z[t_, i_, near[t_, i_, j]] = U(look[t_, i_, j])
print(f'{N} lives, {V} tables | seen {np.isfinite(Z[..., 0]).mean():.2f} of the things, of what it takes for things {(near >= 0).sum() / nb.sum():.2f} are | cosine: hundredth, tenth, median, nine tenths, ninety-nine hundredths')
for lag in (1, 2, 4, 16, 40): x = np.concatenate([(Z[v * T1:(v + 1) * T1 - lag] * Z[v * T1 + lag:(v + 1) * T1]).sum(-1).ravel() for v in range(V)]); x = x[np.isfinite(x)]; print(f'the same thing, {lag:2d} looks apart', qs(x), len(x))
x = np.concatenate([(Z[:, :, a] * Z[:, :, b]).sum(-1).ravel() for a, b in ((0, 1), (0, 2), (1, 2))]); print('two things of one table, same look', qs(x[np.isfinite(x)]))
k = r.permutation(N); x = (Z * Z[:, k]).sum(-1)[:, k != ix].ravel(); print('things of two tables', qs(x[np.isfinite(x)]))
F_ = d['near']; ghosts = [(look[:, :, j] * look[:, :, j2]).sum(-1)[(F_[:, :, j] < 0) & (j < nb) & (F_[:, :, j2] >= 0) & (j2 < nb)] for j in range(3) for j2 in range(3) if j != j2]; print('a place wrongly taken for a thing, with a true one', qs(np.concatenate(ghosts)))
q = np.load(H + 'ear/voices_one.npz'); ln = np.load(H + 'ear/one_ear.npz'); ok = q['ok'] & np.isin(q['word'], q['exam_words']) & np.isin(q['who'], q['exam_people']); rows = [np.where((q['word'] == w) & ok)[0] for w in np.unique(q['word'][ok])]; Z8 = 1.4 * q['z']; X = 1.4 * U(q['shape'] - ln['mean'])
two = lambda x: (n1(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1); cube = lambda x: (two(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1)
ft = np.load(H + 'hand/diary_feat_29.npz'); XY = d['XY'].astype(np.float32); valid = (np.arange(3)[None, None] < nb[:, :, None])[..., None]
def centred(a): m = (a * valid).reshape(-1, a.shape[-1]).sum(0) / valid.sum(); return U(a - m) * valid      # less what every thing has (one number a cell for all lives: could be learnt before birth)
E64, L64 = centred(ft['eye64'].astype(np.float32)), centred(ft['lot64'].astype(np.float32)); PC = d['piece'].reshape(T, N, 3, -1)[..., :].astype(np.float32) / 255; PC = PC - PC.mean(-1, keepdims=True) * 0; m_ = PC[valid[..., 0]].mean(0); Q_ = PC[valid[..., 0]][::7] - m_; V_ = np.linalg.svd(Q_[r.permutation(len(Q_))[:2500]], full_matrices=False)[2][:64]; P64 = U((PC - m_) @ V_.T) * valid; del PC, Q_
lo, hi = np.quantile(XY[valid[..., 0]], (.02, .98), axis=0); gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 7), np.linspace(lo[1], hi[1], 4)); WH = np.exp(-(((XY[..., None, 0] - gx.ravel()) / (hi[0] - lo[0]) * 6) ** 2 + ((XY[..., None, 1] - gy.ravel()) / (hi[1] - lo[1]) * 3) ** 2) / 1.0); WH = U(WH) * valid; print('the eye64: the same thing 16 looks apart / two things of a table, median cosine', end=' ')
def alike(A):
    Zz = np.full((T, N, 3, A.shape[-1]), np.nan, np.float32)
    for j in range(3): t_, i_ = np.where((near[:, :, j] >= 0) & (j < nb)); Zz[t_, i_, near[t_, i_, j]] = A[t_, i_, j]
    x = (Zz[:T1 - 16] * Zz[16:T1]).sum(-1).ravel(); y = (Zz[:, :, 0] * Zz[:, :, 1]).sum(-1).ravel(); return f'{np.nanmedian(x):.2f} / {np.nanmedian(y):.2f}'
print(alike(E64), '| by lot', alike(L64), '| straight lines from the piece itself', alike(P64)); two8 = two(look) * valid
join = lambda *a: np.concatenate(a, -1)
class One:
    def __init__(s, name, A, lam=1., out=.1, step=None): s.name, s.A, s.lam, s.out, s.step = name, A.astype(np.float32), lam, out, step; s.c_ = A.shape[-1]
    def birth(s): s.Q = np.zeros((N, 128, s.c_), np.float32); s.P = np.tile(np.eye(s.c_, dtype=np.float32) / s.lam, (N, 1, 1))
    def write(s, u, snd, on):
        u = u * on[:, None]; err = snd - (s.Q @ u[..., None])[..., 0]; Pu = (s.P @ u[..., None])[..., 0]; k = Pu / (1 + (u * Pu).sum(1, keepdims=True)); s.P -= k[:, :, None] * Pu[:, None]; s.P += s.out * u[:, :, None] * u[:, None]; s.Q = s.Q + err[:, :, None] * (k * on[:, None])[:, None]
    def ask(s, a, snd): own = np.einsum('ndc,nkc->nkd', s.Q, a); return (n1(own) * n1(snd)[:, None]).sum(2)
LIST = [One('eight numbers, look x look (as the second sheet)', two8), One('the eye 64', E64), One('an eye by lot, 64', L64), One('straight lines from the piece, 64', P64), One('eight x eight and the eye 64', join(two8, E64)), One('WHERE it stands, alone', WH), One('eight x eight and where', join(two8, WH)), One('eight x eight and where, half as strong', join(two8, .5 * WH)), One('the eye 64 and where', join(E64, WH)), One('the eye 64, eight x eight, and where', join(E64, two8, WH)), One('straight lines 64 and where', join(P64, WH))]
DRAWS = 3; hits, asks, inview, byv = np.zeros((len(LIST) + 1, V)), np.zeros(V), np.zeros(V), 0; said, lamp, probe, word, felt = d['said'], d['lamp'] > 0, d['probe'] > 0, d['word'], d['felt'].astype(np.float32); codes = None
for _ in range(DRAWS):
    [s.birth() for s in LIST]
    for t in range(T):
        v = t // T1; on = said[t] >= 0; rec = np.array([rows[word[t][i, max(said[t][i], 0)]][r.integers(len(rows[word[t][i, max(said[t][i], 0)]]))] for i in ix]); s1 = X[rec] * on[:, None]; w = (on & ~lamp[t]).astype(np.float32); call = on & lamp[t] & probe[t]
        if t % T1 == 0 and v: w[:] = 0      # the doorway: another table's things
        e_ = d['e'][t - 1] if t else np.full(N, 3); hold = e_ < 3
        there = np.where(np.arange(3)[None] < nb[t][:, None], near[t], -2); inview[v] += (call & (there == said[t][:, None]).any(1)).sum(); asks[v] += call.sum(); no = np.where(np.arange(3)[None] < nb[t][:, None], 0, -9.)
        for a, s in enumerate(LIST):
            s.write(np.where(hold[:, None], s.A[t - 1][ix, np.minimum(e_, 2)], 0.), s1, w * hold); p = (s.ask(s.A[t], s1) + no).argmax(1); hits[a, v] += (call & (there[ix, p] == said[t])).sum()
print(f'calls {asks.astype(int)}, the called one was in view at {inview.sum() / asks.sum():.2f} | {time.time() - t0:.0f} s')
for s, h in zip(LIST, hits): print(f'{s.name:46s} points at the called one ' + ' '.join(f'{x:.3f}' for x in h / asks) + f'   mean {h.sum() / asks.sum():.3f}')
