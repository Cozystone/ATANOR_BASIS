import re; src = open('babble.py', encoding='utf-8').read().split("C, K = 1500, 60;")[0]; exec(src)
for C, K in ((300, 15), (600, 30), (800, 40), (1500, 60)):
    B = rs.randn(C, 128) / 128 ** .5
    def code(x): a = x @ B.T; th = -np.partition(-a, K, axis=-1)[..., K:K + 1]; c = np.maximum(a - th, 0); return u(c)
    for name, share, heard in (('all twelve as often', np.ones(12) / 12, 2000), ('three names, nine others seldom', np.r_[np.ones(3) * .25, np.ones(9) * .25 / 9], 2000), ('one name heard 300 times, then two new ones ten times each', None, 320)):
        L = np.zeros((128, C))
        for t in range(heard): w = (rs.choice(12, p=share) if share is not None else 0 if t < 300 else 1 + t % 2); x = X[w, rs.randint(9)]; c = code(x); L += .2 * np.outer(x - L @ c, c)
        out = []
        for st_ in (3, 5, 8):
            y = u(rs.randn(1500, 128))
            for _ in range(st_): y = u(code(y) @ L.T + 1e-9 * rs.randn(1500, 128))
            cs = y @ W.T; j = cs.argmax(1); good = cs.max(1) > .8; s = np.bincount(j[good], minlength=12) / max(good.sum(), 1); out.append(f'{st_} thoughts: one word {good.mean():.2f}, words {len(set(j[good]))}, rarest {s[s > 0].min() if good.any() else 0:.2f}')
        print(C, K, f'{name:58s}', ' | '.join(out), f'{time.time() - t0:.0f}s')
