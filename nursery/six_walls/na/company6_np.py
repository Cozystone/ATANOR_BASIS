"""(12-30 07:55, seat na) The sixth make, without a brain: every place gets a tag of its own, D signs drawn by lot when he first leaves it (no list: the tags lie over each other in one table).   python company6_np.py SEED REP [FORMS]
   look -> tag (table 1, address = cells for one thing, two, three) ; the tag that comes back is cleaned by the table of tags (tag -> tag, table 2) once or twice ; the clean tag calls back what was held there and what the place looked like (table 2).
   how much of ONE place it is: purity of the raw tag (mean v2)^2 / mean v4 = 1 for one place, 1/2 for two alike, 1/3 for many ; amount = its length ; seen = how well the place that comes back looks like what is before him
   rows: again, .97, .95, .9, one other, one hidden, never of the same things, never all new.   what is printed first: how often the clean tag is the right place's (cos > .8) ; then the signs"""
import sys, numpy as np, itertools; SEED, REP = int(sys.argv[1]), int(sys.argv[2]); exec(open('company4_np.py', encoding='utf-8').read().split("FORMS = sys.argv")[0].split('SEED, REP = int(sys.argv[1]), int(sys.argv[2]);')[1].lstrip())
D = int(sys.argv[4]) if len(sys.argv) > 4 else 512; FORMS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['pair:128:.02:1+three:128:.03:1', 'sum:64:.03:.6+pair:96:.02:1+three:96:.03:1', 'three:256:.03:1']; A_ = {f: Address(f) for f in FORMS}; FS = Cells('sum', 64, .05, True); KINDS = ('again', '.97', '.95', '.9', 'one other', 'one hidden', 'never, same things', 'never, new')
def home(N, two):
    t = u(g.normal(size=(N, 3, 8)))
    for r in range(1, 5): t[r, 0] = t[0, (r - 1) % 3]; t[r, 1] = t[0, r % 3] if two else t[r, 1]
    return t, np.zeros((0, 3, 8))
WORLDS = [(f"{N} of {K if K else 'own'}", (lambda K=K, N=N: world(K, N))) for K, N in ((0, 12), (0, 50), (0, 200), (6, 12), (8, 30), (12, 30), (12, 100), (20, 200))] + [('12, home shares one', lambda: home(12, False)), ('12, home shares two', lambda: home(12, True)), ('50, home shares two', lambda: home(50, True))]; ROW = {f: [] for f in A_}
for wi, (name, make) in enumerate(WORLDS):
    for form, A in A_.items():
        for r in range(REP if '200' not in name and '100' not in name else max(1, REP // 4)):
            t, nv = make(); N = len(t); G = g.choice([-1., 1.], size=(N, D)) / D ** .5; W1 = write_(A(t), G); G1 = np.linalg.pinv(G) @ G if N < D else None; X = g.normal(size=(N, 64)); W2 = np.linalg.pinv(G) @ np.concatenate([X, FS(t)], 1)      # table 2 as an exact table would hold it (N well under D)
            new = u(g.normal(size=(60, 3, 8))); j = g.integers(0, 3, N); oth, hid = t.copy(), t.copy(); oth[np.arange(N), j] = u(g.normal(size=(N, 8))); hid[np.arange(N), j] = 0
            for k, L in enumerate((t, jit(t, .97), jit(t, .95), jit(t, .9), oth, hid, nv, new)):
                if len(L) == 0: continue
                v = A(L) @ W1.T; am = np.linalg.norm(v, axis=1); m2 = (v ** 2).mean(1); pu = m2 ** 2 / np.maximum((v ** 4).mean(1), 1e-30); s_ = np.sign(v) / D ** .5; in_ = ((s_ @ G1) * s_).sum(1)
                for _ in range(2): s_ = s_ @ G1; s_ = np.sign(s_) / D ** .5
                back = s_ @ W2; pic = back[:, 64:]; seen = (pic * FS(L)).sum(1) / np.maximum(np.linalg.norm(pic, axis=1), .3); best = np.abs(s_ @ G.T).max(1); right = (s_ * G[:len(L)]).sum(1) > .8 if k < 6 else np.zeros(len(L)); like = (back[:, :64] * X[:len(L)]).sum(1) / np.maximum(np.linalg.norm(back[:, :64], axis=1) * np.linalg.norm(X[:len(L)], axis=1), 1e-9) if k < 6 else np.zeros(len(L)); ROW[form].append(np.stack([np.full(len(L), wi), np.full(len(L), k), right, best > .8, am, pu, in_, seen, like, np.arange(len(L)) == 0], 1))
q = lambda x: '%.2f (%.2f .. %.2f)' % tuple(np.quantile(x, (.5, .1, .9))) if len(x) else '-'
for form in A_:
    R = np.concatenate(ROW[form]); print('==', form, '| tags of', D, '| right place, some one place | length of the raw tag | purity | inside the known tags | looks like what is seen | what comes back is what was held (cos)')
    for wi, (name, _) in enumerate(WORLDS):
        for k, nm in enumerate(KINDS): x = R[(R[:, 0] == wi) & (R[:, 1] == k)]; len(x) and print(f'   {name:22s}{nm:20s} {x[:, 2].mean():.2f} {x[:, 3].mean():.2f} | ' + ' | '.join(q(x[:, c]) for c in (4, 5, 6, 7, 8)), flush=True)
np.savez('company6.npz', **{f'f{i}': np.concatenate(ROW[f]) for i, f in enumerate(A_)}, forms=np.array(FORMS))
