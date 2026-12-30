"""makes kinds_widen.py out of kinds_life9.py: WHAT WOULD SHE CALL IT? (the lead, 12-30 11:10)   At the end of every home a thing is held up and her own guessing sheet says a name, or nothing (firmness under .25: she keeps silent).
SAME her kind in a new dress | NEAR a never-met thing whose kind-half is near (cos .6 to .8) to a kind she has heard named here (a cow after a dog) | DRESS a never-met thing that only wears the last dress of that kind | NEW nothing alike.   Then the parent says the right name of NEAR once while she holds it: what does she call it afterwards, and does the dog keep its name?"""
s = open('kinds_life9.py', encoding='utf-8').read()
def one(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
one("STEP = np.where(has('quick'), .3, ETA)", "STEP = np.where(has('still'), 0., np.where(has('quick'), .3, ETA))")
one("h_ = 0\nstore", '''cnt = np.zeros((n, KT)); WID = []
def widen():
    k6, o6 = same(kinds), same(others); q = cnt * (1 + 1e-3 * same(rs.rand(N, KT))); j = q.argmax(1) if E('MOSTLY', '1') == '1' else q.argmax(1); ok = cnt[i, j] > 0; ids = i; near = None
    c = un1(rs.randn(N, 4000, 4)); kj = np.stack([kinds] * M).reshape(n, KT, 4)[i, j]; cs = np.einsum('nmd,nd->nm', same(c), kj); mx = np.einsum('nmd,nkd->nmk', same(c), k6); mx[i[:, None], np.arange(4000)[None], j[:, None]] = -1; far = mx.max(2) < .45; good = (cs > .6) & (cs < .8) & far; p = good.argmax(1); kn = same(c)[i, p]; ok &= good.any(1); nw = (np.maximum(cs, mx.max(2)) < .3); p2 = nw.argmax(1); knew = same(c)[i, p2]; ok &= nw.any(1)
    onew = un1(rs.randn(N, 3, 4)); onew = same(onew); dj = o6[i, O6[i, j]]
    pt = lambda k, o: un1(np.where(same(shape_is)[:, None], np.concatenate([o, k], 1), np.concatenate([k, o], 1)) + .15 * same(rs.randn(N, 8)) / 8 ** .5)
    kn_ = (B['heard'] > 0).astype(float); c0 = np.minimum(B['heard'].sum(1), 60)[:, None]; off = (20 * M0 + c0 * (B['mean'] * kn_[..., None]).sum(1) / np.maximum(kn_.sum(1, keepdims=True), 1)) / (20 + c0); Y = un1(W12.mean(1)[None] - off[:, None])      # how each of twelve words sounds to her
    h9 = B['hot']
    def says(x, Nk): z = un1(np.einsum('nij,nj->ni', B['Lk'][i, h9], x)); g = np.einsum('nqd,nd->nq', Nk[:, :8], z); f = np.linalg.norm(g, axis=1); w = np.einsum('nwd,nd->nw', Y, un1(g)).argmax(1); return np.where(f > .25, w, -1), f
    Nk = B['Nk'][i, h9].copy(); wj, wn = word[i, j], word[:, KT]; tests = [pt(kj, onew[:, 0]), pt(kn, onew[:, 1]), pt(knew, dj), pt(knew, onew[:, 2])]; res = []
    for x in tests: w, f = says(x, Nk); known = (word[:, :KT] == w[:, None]).any(1); res.append(np.stack([w == wj, known & (w != wj), w < 0, f]))
    for times in range(3):      # the parent says its right name while she holds it
        x = pt(kn, same(un1(rs.randn(N, 4)))); z = un1(np.einsum('nij,nj->ni', B['Lk'][i, h9], x)); Nk[:, :8] += .8 * (Y[i, wn] - np.einsum('nqd,nd->nq', Nk[:, :8], z))[:, :, None] * z[:, None]; w, f = says(pt(kn, same(un1(rs.randn(N, 4)))), Nk); w2, _ = says(pt(kj, same(un1(rs.randn(N, 4)))), Nk); res.append(np.stack([w == wj, w == wn, w < 0, w2 == wj]))
    WID.append((np.array(res, float), ok))
h_ = 0
store''')
one("    lamp = tell >= 0; say = np.where(lamp, tell, met);", "    if t % T1 == 0: cnt[:] = 0\n    lamp = tell >= 0; say = np.where(lamp, tell, met);")
one("; metO = np.where(met >= 0, O6[i, np.maximum(met, 0)], 0); fed = met == food;", "; metO = np.where(met >= 0, O6[i, np.maximum(met, 0)], 0); cnt[i, np.maximum(met, 0)] += met >= 0; fed = met == food;")
one("    if t == T: break\n", "    if t and (t % T1 == T1 - 1): widen()\n    if t == T: break\n")
s = s.replace('mouth/klife9_', 'mouth/kwiden_') + '''
Z = np.array([w[0] for w in WID]); K = np.array([w[1] for w in WID]).astype(float); half = len(Z) // 2      # homes, tests, 4, n
sh = lambda a, m, lo, hi: (a[lo:hi] * K[lo:hi]).reshape(hi - lo, M, N)[:, m].sum() / max(K[lo:hi].reshape(hi - lo, M, N)[:, m].sum(), 1)
for lo, hi, nm in ((0, 2, 'homes 1-2'), (half, len(Z), 'late homes')):
    for m, w in enumerate(WAYS): print(f'{nm:10s} {w:26s} | ' + ' | '.join(f"{q} her word for it .{100 * sh(Z[:, j, 0], m, lo, hi):02.0f} another word .{100 * sh(Z[:, j, 1], m, lo, hi):02.0f} silent .{100 * sh(Z[:, j, 2], m, lo, hi):02.0f}" for j, q in enumerate(('SAME', 'NEAR', 'DRESS', 'NEW'))) + ' | told right 1 2 3 times: still the old word ' + ' '.join('%.2f' % sh(Z[:, 4 + j, 0], m, lo, hi) for j in range(3)) + ', the right one ' + ' '.join('%.2f' % sh(Z[:, 4 + j, 1], m, lo, hi) for j in range(3)) + ', the old thing keeps its name ' + ' '.join('%.2f' % sh(Z[:, 4 + j, 3], m, lo, hi) for j in range(3)))
'''
open('kinds_widen.py', 'w', encoding='utf-8').write(s)
