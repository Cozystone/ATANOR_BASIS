import ast
s = open('half2_np.py', encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:120], s.count(a)); s = s.replace(a, b)
cut = s.index("# the exam: the word first, the thing later"); s = s[:cut]
r('"""A home that does not show everything at once', '''"""newname_np.py (12-30 09:25, speech): IS THE TENTH NAME FASTER THAN THE FIRST?  The half-seen home of half2_np.py, and at some ages (AGES) every child is given, in a branch of her life that is thrown away afterwards, a thing she never saw with a word that never was its name:
    h times (HN) her hand is on it and it is named, each time a known thing with its name after it; two looks later somebody says the name (lamp) while it is not there; after one more look it lies there between two known things: does she go to it?  Beside it: the same without that last word
  way ... grows   how strongly a name is written over a thing that has no name yet is not given: it is read off her own life, one number, nought at birth: how well the names of the things she knows have held.  A fifth is what is born; the rest, up to the whole, comes with that number, and only where the thing is still unknown
  way ... quick   the same with that number at one from birth on (a rule: always write a new name at once)
  TALK=.6         a home whose words mostly mean nothing: at so many looks somebody says one of twelve words by lot, over the name too
A home that does not show everything at once''')
r("LAMPLESS = has('lampless');", "LAMPLESS = has('lampless'); GROWS, QUICK, cst = has('grows'), has('quick'), np.zeros(n);")
r("    if learn: Q = (Q * .999 + ((so - (Q @ u[..., None])[..., 0]) * (.2 * (others & tch & ~lamp_))[:, None])[..., None] * u[:, None]).astype(f32)\n", "    global cst\n    if learn: pq = (Q @ u[..., None])[..., 0]; kn9 = np.minimum(np.sqrt((pq * pq).sum(1)) / 1.4, 1); w9 = others & tch & ~lamp_; g9 = .2 + .8 * np.where(QUICK, 1., cst * GROWS) * (1 - kn9); cst = cst + RC * kn9 * (np.maximum((us(pq) * us(so)).sum(1), 0) - cst) * w9; Q = (Q * .999 + ((so - pq) * (g9 * w9)[:, None])[..., None] * u[:, None]).astype(f32)\n")
r("* (.2 * (others & tch & ~lamp_))[:, None])[..., None] * uy[:, None]).astype(f32)", "* (g9 * w9)[:, None])[..., None] * uy[:, None]).astype(f32)")
r("PARTS = 6; Q_ = T // PARTS;", """RC = float(E('RC', .05)); AGES = [int(x) for x in E('AGES', '0,60,200,600,1800').split(',')]; HN = [int(x) for x in E('HN', '1,2,3,5,8').split(',')]; G = int(E('ASK', 4)); GL = ['st', 'Q', 'Rq', 'heard', 'mean', 'held', 'gk', 'gb9', 'wt9', 'fedl', 'pend', 'pk9', 'Wg', 'ws9', 'wp9', 'wl9', 'cst']; NEWN = {}; CAME = np.zeros(n)
cp = lambda x: tuple(cp(y) for y in x) if isinstance(x, tuple) else {k: cp(v) for k, v in x.items()} if isinstance(x, dict) else x.copy()
thing7 = same(np.random.RandomState(SEED + 5).rand(N, 12)); thing7[i[:, None], thing] = 9; thing7 = np.concatenate([thing, thing7.argmin(1)[:, None]], 1); word7 = same(np.random.RandomState(SEED + 6).rand(N, 12)); word7[i[:, None], word] = 9; word7 = np.concatenate([word, word7.argmin(1)[:, None]], 1)      # the seventh: a thing and a word that are not hers yet
def newname(age, store_):
    g_ = globals(); keep = {k: cp(g_[k]) for k in GL}; rq = np.random.RandomState(SEED + 77 + age); rs0 = rs.get_state(); rs.seed(SEED + 78 + age); go, come = np.zeros((len(HN), 2, M)), np.zeros((len(HN), 2, M))
    for hi, h in enumerate(HN):
        for told in (1, 0):
            for g in range(G):
                for k in GL: g_[k] = cp(keep[k])
                g_['pend'] = np.zeros((n, 8), f32); od = same(rq.rand(N, KT).argsort(1)); od = np.concatenate([np.full((n, 1), 6), od], 1); sto = np.full(n, .4, f32); see = lambda tb: LOOKS[thing7[i[:, None], tb]]
                def one_look(ks, hand, w_, lit):      # which three lie there; what her hand is on (index in ks, -1 nothing); which word, with the lamp?
                    pl = same(rq.rand(N, 3).argsort(1)); tb = od[:, ks][i[:, None], pl]; L_ = see(tb); f_ = REST.copy()
                    if hand >= 0: e_ = pl.argsort(1)[:, hand]; f_ = np.concatenate([L_[i, e_], E4[e_], E4[e_], np.zeros((n, 1))], 1).astype(f32)
                    u_ = np.tile(rq.rand(N), M); lg, s2, _, _ = look_at(L_, sto, word7[i, od[:, w_]] if w_ >= 0 else np.full(n, -1), np.full(n, lit), f_, g_['st'], u_); g_['st'] = s2; a, _ = act(lg, u_); return np.where(a < 3, tb[i, np.minimum(a, 2)], -1)
                for j in range(h): one_look([0, 1, 2], 0, 0, False); one_look([1, 2, 3], 1 + j % 2, 2 + j % 2, False)
                one_look([1, 2, 3], -1, -1, False); one_look([2, 3, 4], -1, -1, False); g_['CAME'] = np.zeros(n); one_look([2, 3, 4], -1, 0 if told else -1, bool(told))
                if told: x7 = LOOKS[thing7[:, 6]]; come[hi, 0] += by(np.minimum(CAME, 1)) / N / G; pc = g_['pend']; come[hi, 1] += by((us(pc) * us(x7)).sum(1)) / N / G
                one_look([2, 3, 4], -1, -1, False); go[hi, 1 - told] += by(one_look([0, 4, 5], -1, -1, False) == 6) / N / G
    for k in GL: g_[k] = keep[k]
    rs.set_state(rs0); NEWN[age] = (go, come, cst.reshape(M, N).mean(1).copy(), wval(LOOKS[thing7[:, 6]]).reshape(M, N).mean(1).copy())
PARTS = 6; Q_ = T // PARTS;""")
r("for t in range(T):\n    look = LOOKS[thing[i[:, None], tab]]; lamp = tell >= 0;", "for t in range(T):\n    if t in AGES: newname(t, store)\n    look = LOOKS[thing[i[:, None], tab]]; lamp = tell >= 0;")
r("if TRACE: np.savez(TRACE,", "T in AGES and newname(T, store)\nif TRACE: np.savez(TRACE,")
s += '''print('a new thing with a new name, given at an age (looks lived): named h times in her hand, then called; goes there (without the call) | how strongly a look comes at the call, how like the right one | how well names have held, what a telling of it is worth before anything was told of it')
for m_, k in enumerate(WAYS):
    for ag in AGES:
        if ag in NEWN: go, come, c_, w_ = NEWN[ag]; print(f"  {k:34s} | {ag:5d} | " + ' '.join(f"{h}: {go[x, 0, m_]:.2f} ({go[x, 1, m_]:.2f})" for x, h in enumerate(HN)) + ' | ' + ' '.join(f"{come[x, 0, m_]:.2f}/{come[x, 1, m_]:.2f}" for x in range(len(HN))) + f' | {c_[m_]:.2f} {w_[m_]:.2f}', flush=True)
json.dump(dict(ways=WAYS, ages=AGES, hn=HN, go=[NEWN[a_][0].tolist() for a_ in AGES if a_ in NEWN], come=[NEWN[a_][1].tolist() for a_ in AGES if a_ in NEWN], hold=[NEWN[a_][2].tolist() for a_ in AGES if a_ in NEWN], worth=[NEWN[a_][3].tolist() for a_ in AGES if a_ in NEWN], rows=[{k: v.tolist() for k, v in r.items()} for r in rows], N=N, Q=Q_), open(S_ + f"mouth/newname_{BRAIN}_{SEED}{E('TAG', '')}.json", 'w')); print(f'{time.time() - t0:.0f} s')
'''
ast.parse(s); open('newname_np.py', 'w', encoding='utf-8', newline='\n').write(s); print('ok', len(s))
