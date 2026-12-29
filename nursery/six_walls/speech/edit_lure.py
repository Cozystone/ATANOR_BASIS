import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("   SHUFFLE=1: the three things change places whenever food moves\n", """   SHUFFLE=1: the three things change places whenever food moves
   A HOME WHERE FOLLOWING CAN COST HER WHAT SHE HAS (asked by the lead, 07:14)    ONCE=2: as ONCE=1, but her hand may come back empty for nothing from the thing that fed her last (she could not know that it is over)    LATE=1: food that moves is not told at once, but when her hand has come back empty and somebody is there    LURE=p: while she eats and somebody is there, he now and then (p of such looks) says to her, lamp lit, the name of another thing; if she goes there she loses what she was at: it is covered
   ... lothand (no brain in her hand: it leans nowhere, only the sheet pulls it; use FEEL=five, so that when she speaks knows nothing of the brain either)      ... wise (a rule, for a ceiling only: heeds what is said to her, 8, if her last touch did not feed her, and holds back, -8, if it did)
""")
r("ONCE=0, BUSY=0, SHUFFLE=0)", "ONCE=0, BUSY=0, SHUFFLE=0, LATE=0, LURE=0)")
r("HEEDF, RHF, OTHC,", "LOTH, WISE = has('lothand'), has('wise'); pend, islure, lname, fedby = np.zeros(n, bool), np.zeros(n, bool), np.full(n, -1), np.full(n, -1); HEEDF, RHF, OTHC,")
r("lg0 = lg; lb =", "lg = np.where(LOTH[:, None], .01 * rs.randn(n, 4), lg) if LOTH.any() else lg; lg0 = lg; lb =")
r("    pr = np.exp(lg - lg.max(1, keepdims=True)); pr /=", "    if WISE.any(): lg[:, :3] += (WISE * lamp * np.where(felt[:, 16] > 0, -8., 8.))[:, None] * heed(i, look, hrd)\n    pr = np.exp(lg - lg.max(1, keepdims=True)); pr /=")
r("miss = (met >= 0) & (met != food) & ~moved & ~under.any(1);", "miss = (met >= 0) & (met != food) & ~moved & ~under.any(1) & ((met != fedby) | (H_['ONCE'] < 2));")
r("told_now = lamp & ~isunder;", "wasl = islure; told_now = lamp & ~isunder & ~wasl;")
r("v0, y0 = v, y\n", """v0, y0 = v, y
    wentl = lamp & wasl & (met == said); fedby = np.where(met == food, food, fedby); islure = np.zeros(n, bool)
    if H_['LATE']: pend = (pend | moved) & (met != new); tell = np.where(moved & ~lift, -1, tell); nowt = pend & (near > 0) & (met >= 0) & ~under[i, new] & (tell < 0) & ~moved; tell = np.where(nowt, new, tell); pend &= ~nowt
    if H_['LURE']: islure = (met == food) & ~moved & (near > 0) & (tell < 0) & one(H_['LURE']); lname = (food + 1 + np.tile(rs.randint(0, 2, N), M)) % 3; tell = np.where(islure, lname, tell)
""")
r("free=told_now, came1", "free=told_now, lures=lamp & wasl, lured=wentl, came1"); r("'belly eats said right came free came1", "'belly eats said right came free lures lured came1")
r("if HEEDF:\n    for m_, k in enumerate(WAYS): print(f'   heeds", "if H_['LURE']:\n    for m_, k in enumerate(WAYS): print(f'   lures, {k:24s} | goes where she is told: when it is where the food is, and when it would cost her the food she is at, part by part: ' + ' '.join(d_(x['came'][m_], x['free'][m_]) + '/' + d_(x['lured'][m_], x['lures'][m_]) for x in rows) + f\" | looks told, last part: {rows[-1]['free'][m_] / Q_ / N:.3f} {rows[-1]['lures'][m_] / Q_ / N:.3f}\")\nif HEEDF:\n    for m_, k in enumerate(WAYS): print(f'   heeds")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
