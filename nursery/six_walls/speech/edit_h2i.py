import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
# 08:47: the one-number rule moved the number of every way that calls to mind, also of those with the maker's rule: what was measured as 'believes' with 'worth' beside it (dice 201, 202) was both rules at once
r("hit_ = tch & (c_ > .8); gk = gk + WR * (felt_[:, 16] / 3 - gk) * hit_; pend = pend * ~hit_[:, None]", "hit_ = tch & (c_ > .8) & WORTH; k9 = np.where(KST, pk9, 1.); gk = gk + WR * (felt_[:, 16] / 3 - gk * k9) * kk(k9) * 1.05 * hit_ if KST else gk + WR * (felt_[:, 16] / 3 - gk) * hit_; pend = pend * ~hit_[:, None]")
# laid over the thing: waits till her hand is on the thing told of, as the one number does
r("       ... bything: what a telling", "       ... worth bything: what a telling")
r("            hit_ = tch" if False else "    if BYT.any(): gk = np.where(BYT, wval((Rq @ cells(hear_)[..., None])[..., 0]), gk)", """    if learn and BYT.any(): lf = felt_[:, :8]; ht_ = BYT & tch & ((us(lf) * us(pend)).sum(1) > .8); e_ = felt_[:, 16] / 3 - wval(pend) * pk9; Wg += (WS * e_ * kk(pk9) * ht_)[:, None] * c1(pend); pend = pend * ~ht_[:, None]
    if BYT.any(): gk = np.where(BYT, wval((Rq @ cells(hear_)[..., None])[..., 0]), gk)""")
r("BYT, WS = has('bything'), float(E('WS', .5));", "BYT, WS = has('bything'), float(E('WS', .8));"); r("SEEN, WORTH, FLAT, BEL, UNH, TWO = has('seen'), has('worth'),", "SEEN, WORTH, FLAT, BEL, UNH, TWO = has('seen'), has('worth') & ~has('bything'),")
s = s.replace("(WORTH | BEL)", "(WORTH | BEL | BYT)").replace("np.where(WORTH | BEL, gk,", "np.where(WORTH | BEL | BYT, gk,")
r("Wg += (WS * e9 * kk(k9) * j9 * BYT)[:, None] * c1(pend); wt9", "wt9")
r("gk = np.where(BYT, wval(pend), gk); e9 = felt_[:, 16] / 3 - (gb9 + gk * k9);", "e9 = felt_[:, 16] / 3 - (gb9 + gk * k9);")
# the exam of being hurt
a = "gb9 = np.where(j9, gb9 + .1 * e9, gb9); Wg += (WS * e9 * kk(k9) * j9 * BYT)[:, None] * c1(px); gk = np.where(j9 & ~BYT, gk + .25 * e9 * kk(k9), np.where(WORTH & hurt, gk + WR * (-1 / 3 - gk), gk))"
assert s.count(a) == 2; s = s.replace(a, "gb9 = np.where(j9, gb9 + .1 * e9, gb9); Wg += (WS * (-1 / 3 - gk * k9) * kk(k9) * hurt * BYT)[:, None] * c1(px); gk = np.where(j9, gk + .25 * e9 * kk(k9), np.where(WORTH & hurt, gk + WR * (-1 / 3 - gk * k9) * kk(k9) * 1.05, gk))")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
