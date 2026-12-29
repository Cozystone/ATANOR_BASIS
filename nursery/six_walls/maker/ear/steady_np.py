"""seat maker, 12-30 07:24: what stands where something stood a moment ago is the same thing.  A thing that turns or stands elsewhere looks different to the eye (likeness .82 after 10 to 30 degrees, a tenth under .34); shown each thing always with its own mean look the ear's sheet points right .72 instead of .57 (told which is which: .73).
Here nobody is told: up to three threads through time.  A place belongs to the thread that was nearest a moment ago (under 24 dots); the one I pushed went to where the change was seen; what is left over (somebody moved it, it was hidden) goes by exclusion and by its look.  Every thread keeps the look gathered so far.  How often is a thread one and the same thing, and how well does the sheet point with looks steadied like that?"""
import numpy as np, sys, time; H = 'WORK/maker/'; t0 = time.time(); r = np.random.default_rng(5); FILE = sys.argv[1] if len(sys.argv) > 1 else H + 'hand/diary_pieces_body_g5_29.npz'; d = dict(np.load(FILE)); V = int(d['visits']); T, N = d['look'].shape[:2]; T1 = T // V; ix = np.arange(N); U = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); n1 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01); two = lambda x: (n1(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1)
look, near, nb, said, lamp, probe, word, e_, XY = d['look'].astype(np.float32), d['near'], d['nb'], d['said'], d['lamp'] > 0, d['probe'] > 0, d['word'], d['e'], d['XY'].astype(np.float32); ok_ = np.arange(3)[None, None] < nb[:, :, None]
q = np.load(H + 'ear/voices_one.npz'); ln = np.load(H + 'ear/one_ear.npz'); ok = q['ok'] & np.isin(q['word'], q['exam_words']) & np.isin(q['who'], q['exam_people']); rows = [np.where((q['word'] == w) & ok)[0] for w in np.unique(q['word'][ok])]; X = 1.4 * U(q['shape'] - ln['mean'])
class Threads:      # one life.  th: [where, look gathered, how many looks gathered, when last seen]
    def __init__(s, near_by=24., most=3, cap=12, push=True, rest=.3): s.th, s.near_by, s.most, s.cap, s.push, s.rest, s.id = [], near_by, most, cap, push, rest, 0
    def see(s, t, xy, z, went):      # xy m x 2, z m x 8 (length one), went: (from, to) of my own push or None -> which thread each place is, and the steadied looks
        if went is not None and s.push and s.th:
            a = [np.linalg.norm(h[0] - went[0]) for h in s.th]; h = s.th[int(np.argmin(a))]
            if min(a) < 20: h[0] = went[1].copy()
        m = len(xy); mine = [-1] * m; left = list(range(len(s.th)))
        if m and left:
            D = np.array([[np.linalg.norm(h[0] - p) for h in s.th] for p in xy])
            while D.min() < s.near_by: a, b = np.unravel_index(D.argmin(), D.shape); mine[a] = b; left.remove(b); D[a], D[:, b] = 1e9, 1e9
        free = [a for a in range(m) if mine[a] < 0]
        while free and left:      # what is left over: the most alike first
            L = np.array([[float(z[a] @ U(s.th[b][1])) for b in left] for a in free]); a, b = np.unravel_index(L.argmax(), L.shape)
            if L[a, b] < s.rest and len(s.th) < s.most: break
            if L[a, b] < s.rest - .6: break
            mine[free[a]] = left[b]; free.pop(a); left.pop(b)
        for a in free:
            if len(s.th) < s.most: s.th.append([xy[a].copy(), np.zeros(8, np.float32), 0, t]); mine[a] = len(s.th) - 1
        out = z.copy()
        for a in range(m):
            if mine[a] >= 0: h = s.th[mine[a]]; h[2] = min(h[2] + 1, s.cap); h[1] = h[1] + (z[a] - h[1]) / h[2]; h[0] = xy[a].copy(); h[3] = t; out[a] = U(h[1])
        return mine, out
po = d['pushed']; HD = None
def spot(p):      # where a place on the table is seen in the picture: a map fitted to the diary itself (true place -> dots), only to say where a pushed thing went to, as the eye's before-and-after picture does (.98 of the time)
    global HD
    if HD is None:
        a, b = [], []
        for j in range(3): t_, i_ = np.where((near[:, :, j] >= 0) & ok_[:, :, j]); a.append(po[t_, i_, near[t_, i_, j], :2]); b.append(XY[t_, i_, j])
        a, b = np.concatenate(a), np.concatenate(b); F = lambda q_: np.stack([np.ones(len(q_)), q_[:, 0], q_[:, 1], q_[:, 0] * q_[:, 1], q_[:, 0] ** 2, q_[:, 1] ** 2], 1); W = np.linalg.lstsq(F(a), b, rcond=None)[0]; HD = lambda q_: F(q_) @ W; print('map of the table, mean error in dots', round(float(np.abs(HD(a) - b).mean()), 1))
    return HD(p)
spot(po[0, :, 0, :2]); SP = np.stack([spot(po[t].reshape(-1, 7)[:, :2]).reshape(N, 3, 2) for t in range(T)])
def run(**kw):
    Z = np.zeros_like(look); same = tot = 0; who = np.full((T, N, 3), -1)
    for i in range(N):
        for v in range(V):
            th = Threads(**kw)
            for t in range(v * T1, v * T1 + T1):
                m = nb[t, i]; went = None
                if t > v * T1 and e_[t - 1, i] < 3:
                    j = e_[t - 1, i]; k = near[t - 1, i, j]
                    if k >= 0: went = (XY[t - 1, i, j], SP[t, i, k].astype(np.float32))
                a, z = th.see(t, XY[t, i, :m], U(look[t, i, :m]), went); Z[t, i, :m] = z; who[t, i, :m] = a
    for i in range(N):      # how far a thread is one thing: every thread against the thing it was most often
        for v in range(V):
            s_ = slice(v * T1, v * T1 + T1); a, b = who[s_, i].ravel(), near[s_, i].ravel()
            for h in range(3): m = (a == h) & (b >= 0); same += np.bincount(b[m], minlength=3).max() if m.any() else 0; tot += m.sum()
    return Z, same / tot
class One:
    def __init__(s, name, A): s.name, s.a = name, two(A) * ok_[..., None]
    def birth(s): s.Q = np.zeros((N, 128, 64), np.float32); s.P = np.tile(np.eye(64, dtype=np.float32), (N, 1, 1))
    def write(s, u, snd, on): u = u * on[:, None]; err = snd - (s.Q @ u[..., None])[..., 0]; Pu = (s.P @ u[..., None])[..., 0]; k = Pu / (1 + (u * Pu).sum(1, keepdims=True)); s.P -= k[:, :, None] * Pu[:, None]; s.P += .1 * u[:, :, None] * u[:, None]; s.Q = s.Q + err[:, :, None] * (k * on[:, None])[:, None]
    def ask(s, a, snd): return (n1(np.einsum('ndc,nkc->nkd', s.Q, a)) * n1(snd)[:, None]).sum(2)
LIST = [One('as it is', look)]
for name, kw in (('threads (24 dots, 12 looks)', {}), ('without my own pushes', dict(push=False)), ('30 dots', dict(near_by=30.)), ('gathered over 4 looks', dict(cap=4)), ('over 40 looks', dict(cap=40)), ('leftovers only when alike (.6)', dict(rest=.6))):
    Z, pure = run(**kw); LIST.append(One(f'{name}: a thread is one thing {pure:.3f}', Z)); print(LIST[-1].name, f'{time.time() - t0:.0f} s', flush=True)
hits, asks, inv = np.zeros(len(LIST)), 0, 0
for D_ in range(2):
    [s.birth() for s in LIST]
    for t in range(1, T):
        on = said[t] >= 0; s_ = np.maximum(said[t], 0); rec = np.array([rows[word[t][i, s_[i]]][r.integers(len(rows[word[t][i, s_[i]]]))] for i in ix]); s1 = X[rec] * on[:, None]; w = (on & ~lamp[t]).astype(np.float32) * (t % T1 != 0); call = on & lamp[t] & probe[t]; there = np.where(ok_[t], near[t], -2); inv += (call & (there == said[t][:, None]).any(1)).sum(); asks += call.sum(); j = e_[t - 1]; h = j < 3
        for a, s in enumerate(LIST): s.write(np.where(h[:, None], s.a[t - 1][ix, np.minimum(j, 2)], 0.), s1, w * h); p = (s.ask(s.a[t], s1) + np.where(ok_[t], 0, -9.)).argmax(1); hits[a] += (call & (there[ix, p] == said[t])).sum()
print(f'calls {asks}, the called one in view {inv / asks:.2f}')
for s, h in zip(LIST, hits): print(f'{s.name:62s} points at the called one {h / asks:.3f}')
print(f'{time.time() - t0:.0f} s')
