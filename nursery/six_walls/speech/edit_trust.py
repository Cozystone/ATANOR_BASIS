import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("      ... bodyear (the same learning,", "      ... trust (seat maker's form, 12-30 07:30: what is said to her does not reach her brain at all; she thinks without it, and her ear's sheet pulls her hand by one number learnt in this life: what the touch gave less what was expected, times how much the ear had pointed there; steps TR, .25, and .1, trust at birth 1.2, size TG, 16)\n       ... bodyear (the same learning,")
r("RULEE, BODYE = has('ruleear'), has('bodyear');", "RULEE, BODYE, TRUST, TRS, TG = has('ruleear'), has('bodyear'), has('trust'), float(E('TR', .25)), float(E('TG', 16)); tw1, tw0 = np.full(n, 1.2), np.full(n, .3);")
r("port['LAMP'] = (lamp & ~DEAF & ~NOBR & letin)[:, None].astype(f32);", "port['LAMP'] = (lamp & ~DEAF & ~NOBR & letin & ~TRUST)[:, None].astype(f32);")
r("(hrd * (~NOBR & (lamp", "(hrd * (~NOBR & ~(TRUST & lamp) & (lamp")
r("lg = np.where(LOTH[:, None], .01 * rs.randn(n, 4), lg) if LOTH.any() else lg;", "kc = (hk - hk.mean(1, keepdims=True)) * (TRUST & lamp)[:, None]; hk = hk * ~TRUST[:, None]; lg = np.where(LOTH[:, None], .01 * rs.randn(n, 4), lg) if LOTH.any() else lg; lg[:, :3] += TG * tw1[:, None] * kc;")
r("    moved = one(H_['HAZ']) & (met >= 0);", "    jt = TRUST & lamp & (e < 3) & (np.abs(kc).sum(1) > .02); kk_ = kc[i, np.minimum(e, 2)]; er_ = dv / .3 - (tw0 + tw1 * kk_); tw0 += .1 * er_ * jt; tw1 += TRS * er_ * kk_ / (.05 + kk_ ** 2) * jt\n    moved = one(H_['HAZ']) & (met >= 0);")
r("if LISTEN:\n    for m_, k in enumerate(WAYS):", "if TRUST.any(): print('   trust at the end, lowest tenth, middle, highest: ' + ' | '.join(k + ' ' + ' '.join('%.2f' % q for q in np.percentile(tw1.reshape(M, N)[m_], [10, 50, 90])) for m_, k in enumerate(WAYS) if TRUST[m_ * N]))\nif LISTEN:\n    for m_, k in enumerate(WAYS):")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
