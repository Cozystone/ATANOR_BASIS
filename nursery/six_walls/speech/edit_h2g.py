import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
r("       ... unheard: what is said", "       ... bything: what a telling is worth is not one number but laid over the look of the thing told of, as everything in her ear is (81 cells, the ninth of a look is one, so that every thing shares a part with every other): a word that hurt her at this thing says less about the others.  Step WS (.5)\n       ... unheard: what is said")
r("LAMPLESS = has('lampless');", "LAMPLESS = has('lampless'); BYT, WS = has('bything'), float(E('WS', .5)); Wg = np.zeros((n, 81)); c1 = lambda x: (lambda q: (q[:, :, None] * q[:, None, :]).reshape(len(q), 81))(np.concatenate([us(x), np.ones((len(x), 1))], 1) / 2 ** .5); val = lambda x: (Wg * c1(x)).sum(1);")
r("e9 = felt_[:, 16] / 3 - (gb9 + gk * k9); gb9 = np.where(j9, gb9 + .1 * e9, gb9); gk = np.where(j9, gk + .25 * e9 * k9 / 1.05, gk);", "gk = np.where(BYT, val(pend), gk); e9 = felt_[:, 16] / 3 - (gb9 + gk * k9); gb9 = np.where(j9, gb9 + .1 * e9, gb9); gk = np.where(j9 & ~BYT, gk + .25 * e9 * k9 / 1.05, gk); Wg += (WS * e9 * k9 * j9 * BYT)[:, None] * c1(pend);")
r("    gx = np.where(WORTH | BEL, gk, np.where(SEEN | FLAT, 0., IMG));", "    if BYT.any(): gk = np.where(BYT, val((Rq @ cells(hear_)[..., None])[..., 0]), gk)\n    gx = np.where(WORTH | BEL, gk, np.where(SEEN | FLAT, 0., IMG));")
r("gk, gb9 = g0.copy(), b0.copy()\n", "gk, gb9 = g0.copy(), b0.copy(); Wg[:] = W0g\n")
r("g0, b0 = gk.copy(), gb9.copy()", "g0, b0, W0g = gk.copy(), gb9.copy(), Wg.copy()")
r("e9 = -1 / 3 * hurt - (gb9 + gk * hurt); j9 = BEL & (a < 3); gb9 = np.where(j9, gb9 + .1 * e9, gb9); gk = np.where(j9, gk + .25 * e9 * hurt / 1.05,", "px = LOOKS[thing[i, X]]; gk = np.where(BYT, val(px), gk); e9 = -1 / 3 * hurt - (gb9 + gk * hurt); j9 = BEL & (a < 3); gb9 = np.where(j9, gb9 + .1 * e9, gb9); Wg += (WS * e9 * hurt * j9 * BYT)[:, None] * c1(px); gk = np.where(j9 & ~BYT, gk + .25 * e9 * hurt / 1.05,")
# after the eighth he calls her to another thing: has she lost all belief in him, or only about that one?
r("gk = g0\n", """gk = g0; print('and right after the eighth, called to a thing that never hurt her: goes to it'); r4 = np.zeros(M)
for g in range(G):
    od = same(rq.rand(N, KT).argsort(1)); X, Y = od[:, 0], od[:, 1]; st, Q, heeds = base[0], base[1].copy(), base[2]; held = np.zeros((n, 8), f32); felt_ = REST.copy(); sto = np.full(n, .4, f32); gk, gb9 = g0.copy(), b0.copy(); Wg[:] = W0g
    for t in range(3 * RN + 1):
        call = t % 3 == 0; lastc = t == 3 * RN; Z_ = Y if lastc else X; tb = od[:, [0, 2, 3]] if call and not lastc else od[:, [1, 4, 5]] if lastc else od[:, [3, 4, 5]]; pl = same(rq.rand(N, 3).argsort(1)); tb = tb[i[:, None], pl]; u_ = np.tile(rq.rand(N), M); L_ = LOOKS[thing[i[:, None], tb]]; lg, st, _, _ = look_at(L_, sto, np.where(call, word[i, Z_], -1), np.full(n, call), felt_, st, u_, None, False); a, pr = act(lg, u_); got = np.where(a < 3, tb[i, np.minimum(a, 2)], -1); hurt = got == X; felt_ = np.concatenate([np.where((a < 3)[:, None], L_[i, np.minimum(a, 2)], 0.), E4[a], E4[a], -1. * hurt[:, None]], 1).astype(f32)
        if lastc: r4 += by(got == Y) / N / G
        elif call: px = LOOKS[thing[i, X]]; gk = np.where(BYT, val(px), gk); e9 = -1 / 3 * hurt - (gb9 + gk * hurt); j9 = BEL & (a < 3); gb9 = np.where(j9, gb9 + .1 * e9, gb9); Wg += (WS * e9 * hurt * j9 * BYT)[:, None] * c1(px); gk = np.where(j9 & ~BYT, gk + .25 * e9 * hurt / 1.05, np.where(WORTH & hurt, gk + WR * (-1 / 3 - gk), gk))
print('   ' + ' | '.join(f'{k} {r4[m_]:.2f}' for m_, k in enumerate(WAYS))); gk = g0; Wg[:] = W0g
""")
r("r3=r3.tolist(),", "r3=r3.tolist(), r4=r4.tolist(),")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
