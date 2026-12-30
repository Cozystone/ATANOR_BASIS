"""price_call.py (12-30 09:35, speech): where does it pay that the strength of a new name GROWS?   No mind, numpy, one thread.
He puts a thing into her hand and names it (right, or with chance q one of the other names); later he calls that name and three things lie before her: the one named feeds (FEED more than the dry bread she can always have), any other hurts (HURT less than the bread).  She goes to what the word calls to mind if it comes stronger than BAR = HURT / (HURT + FEED) (that is when going is worth it, if the strength were the chance to be right), else she takes the bread.
A first set of six things and names is learnt first (HF hearings each), then a new set comes: value of a call after h hearings of a new name, over the bread.
How a name is written over a thing that has none yet:  weak .2 | half .5 | whole 1 | grown .2 + .8 x how well names have held in the first set ; the known always .2"""
import os, sys, glob, time, importlib.util as U; S_ = 'WORK/'; N, SEED = int(sys.argv[1]), int(sys.argv[2]); E = os.environ.get; import numpy as np; t0 = time.time(); f32 = np.float32; sys.path.insert(0, S_ + 'mouth')
src = open(S_ + 'audit/mouth/port.py', encoding='utf-8').read().split("if __name__ == '__main__':")[0]; port = {}; exec(src, port); eye = port['eye']; q = U.spec_from_file_location('speech_ear', S_ + 'nursery/body/ear.py'); Ea = U.module_from_spec(q); q.loader.exec_module(Ea)
W12 = np.stack([np.stack([Ea.shape(Ea.load(f)) @ Ea.MIX[:, :8] for f in sorted(glob.glob(S_ + f'nursery/body/ear/v2_w{w}_p*.wav'))]) for w in range(12)]); W12 = W12 - W12.mean((0, 1)); W12 = (1.4 * W12 / np.linalg.norm(W12, axis=2, keepdims=True)).astype(f32); lk = eye(np.random.RandomState(1).rand(400, 3)); pk = [0]
for _ in range(11): pk.append(int(np.min([np.linalg.norm(lk - lk[p], axis=1) for p in pk], 0).argmax()))
LK = lk[pk]; LK = (LK / np.linalg.norm(LK, axis=1, keepdims=True)).astype(f32); POL = ['weak', 'half', 'whole', 'grown']; HF, FEED = int(E('HF', 12)), float(E('FEED', .24)); cells = lambda x: (lambda c: (c[:, :, None] * c[:, None, :]).reshape(len(x), 64))(x / np.sqrt((x * x).sum(1, keepdims=True) + 1e-9)); M = len(POL); n = M * N; i = np.arange(n); pol = np.repeat(np.arange(M), N)
for HURT in [float(x) for x in E('HURT', '.16,.36').split(',')]:
    BAR = HURT / (HURT + FEED); print(f'a call answered rightly gives {FEED:g} more than the bread, wrongly {HURT:g} less ; goes when it comes stronger than {BAR:.2f}')
    for q_ in [float(x) for x in E('Q', '0,.1,.3,.5,.7').split(',')]:
        rs = np.random.RandomState(SEED); both = lambda x: np.tile(x, (M,) + (1,) * (x.ndim - 1)); perm, wperm = both(rs.rand(N, 12).argsort(1)), both(rs.rand(N, 12).argsort(1)); R, Q, cst = np.zeros((n, 8, 64), f32), np.zeros((n, 8, 64), f32), np.zeros(n)
        def give(st, j):      # thing j (0..11 of her own order) is in her hand and named
            global R, Q, cst
            b = 6 * (j >= 6); wrong = both(rs.rand(N) < q_); wj = np.where(wrong, b + (j - b + 1 + both(rs.randint(0, 5, N))) % 6, j); y = W12[wperm[i, wj], both(rs.randint(0, 9, N))]; x = LK[perm[i, j]]; u, k = cells(x), cells(y); p = (Q @ u[..., None])[..., 0]; kn = np.minimum(np.sqrt((p * p).sum(1)) / 1.4, 1); ma = np.maximum((p * y).sum(1) / (np.sqrt((p * p).sum(1) * (y * y).sum(1)) + 1e-6), 0); s0 = np.select([pol == 0, pol == 1, pol == 2, pol == 3], [.2, .5, 1., .2 + .8 * cst]); g = .2 + (s0 - .2) * (1 - kn); cst = cst + .05 * kn * (ma - cst); Q = (Q * .999 + ((y - p) * g[:, None])[..., None] * u[:, None]).astype(f32); R = (R * .999 + ((x - (R @ k[..., None])[..., 0]) * g[:, None])[..., None] * k[:, None]).astype(f32)
        def call(j):
            y = W12[wperm[i, j], both(rs.randint(0, 9, N))]; p = (R @ cells(y)[..., None])[..., 0]; big = np.sqrt((p * p).sum(1)); d = both(rs.randint(1, 6, N)); d2 = both(rs.randint(1, 5, N)); d2 = d2 + (d2 >= d); b = 6 * (j >= 6); tb = np.stack([j, b + (j - b + d) % 6, b + (j - b + d2) % 6], 1); c = np.einsum('nkd,nd->nk', LK[perm[i[:, None], tb]], p / np.maximum(big, 1e-6)[:, None]); go = (big > BAR) & (c.max(1) > .8); ok = c.argmax(1) == 0; return np.where(go, np.where(ok, FEED, -HURT), 0.).reshape(M, N).mean(1), go.reshape(M, N).mean(1), (go & ok).reshape(M, N).sum(1) / np.maximum(go.reshape(M, N).sum(1), 1), big.reshape(M, N).mean(1)
        for _ in range(HF):
            for j in both(rs.rand(N, 6).argsort(1)).T: give(None, j)
        res = []
        for h in range(1, 11):
            for j in 6 + both(rs.rand(N, 6).argsort(1)).T: give(None, j)
            res.append(np.mean([call(np.full(n, j)) for j in range(6, 12)], 0))
        res = np.array(res); print(f'  names wrong {q_:g} | how well names held {cst.reshape(M, N).mean(1)[3]:.2f} | value of a call after 1 2 3 4 5 7 10 hearings: ' + ' | '.join(f"{k} " + ' '.join('%+.2f' % res[h - 1, 0, m] for h in (1, 2, 3, 4, 5, 7, 10)) + f' (mean {res[:, 0, m].mean():+.3f})' for m, k in enumerate(POL)), flush=True)
print(f'{time.time() - t0:.0f} s')
