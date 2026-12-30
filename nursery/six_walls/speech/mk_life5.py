"""makes kinds_life5.py out of kinds_life4.py: twins of the same age who never moved (the lead's word, 12-30 10:32).   one: she lives all her days in her first home, her memory goes on ; onew: the same, but her memory is emptied as often as a mover's.   At every door the exam is the same for all: a home never seen, memory empty, her own eye ; then the twins go back to where they were."""
s = open('kinds_life4.py', encoding='utf-8').read()
def one(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
one("CROSS, THIRD, FEW = has('cross'), has('third'), has('few')", "CROSS, THIRD, FEW = has('cross'), has('third'), has('few'); ONEW = has('onew'); ONE = has('one') | ONEW")
one("    if t and t % T1 == 0 and t < T: h_ = t // T1; door();", "    if t and t % T1 == 0 and t < T: old = dict(B={a: cp(b) for a, b in B.items()}, v=[cp(x) for x in (food, left, tab, tell, met, tx, fl, store, w_on, w_i, word, X6, O6, metO)]); h_ = t // T1; door();")
one("    if t in AGES: exam(t)\n", """    if t in AGES: exam(t)
    if t and t % T1 == 0 and t < T and ONE.any():      # the twins who never moved go back home
        sel = lambda m, a, b: tuple(sel(m, x, y) for x, y in zip(a, b)) if isinstance(a, tuple) else np.where(m.reshape(-1, *[1] * (a.ndim - 1)), a, b).astype(b.dtype)
        for a in B: B[a] = sel(ONE & ~ONEW, old['B'][a], B[a])
        food, left, tab, tell, met, tx, fl, store, w_on, w_i, word, X6, O6, metO = [sel(ONE, a, b) for a, b in zip(old['v'], (food, left, tab, tell, met, tx, fl, store, w_on, w_i, word, X6, O6, metO))]
""")
one("new6 = same(look(kinds, deal())); O6 = np.where(ch[:, None], same(dl[0]), O6);", "new6 = same(look(kinds, deal())); p6 = same(dl[0]); d0 = rs.rand(N, KT).argsort(1); new6 = np.where(ONE[:, None, None], same(look(kinds0, others0[np.arange(N)[:, None], d0])), new6); p6 = np.where(ONE[:, None], same(d0), p6); O6 = np.where(ch[:, None], p6, O6);")
one("\nO6 = same(dl[0])\nfor t in range(T + 1):", "\nO6 = same(dl[0]); kinds0, others0 = kinds.copy(), others.copy()\nfor t in range(T + 1):")
one('f"mouth/klife4_{BRAIN}_{SEED}', 'f"mouth/klife5_{BRAIN}_{SEED}')
open('kinds_life5.py', 'w', encoding='utf-8').write(s)
