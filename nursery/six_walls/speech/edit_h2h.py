import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
# how strongly it came to mind (squared) is the k of the maker's rule: learnt with and felt with, so that a well known word loses nothing and a faint one is believed less
r("Wg = np.zeros((n, 81));", "Wg = np.zeros((n, 81)); pk9 = np.ones(n); KST = E('KST', '1') == '1'; kk = lambda k_: k_ / (.05 + k_ * k_);")
r("k9 = (tch & ((us(lf) * us(pend)).sum(1) > .8)).astype(float); j9 = BEL & wt9 & tch;", "k9 = (tch & ((us(lf) * us(pend)).sum(1) > .8)) * (pk9 if KST else 1.); j9 = BEL & wt9 & tch;")
r("gk = np.where(j9 & ~BYT, gk + .25 * e9 * k9 / 1.05, gk); Wg += (WS * e9 * k9 * j9 * BYT)[:, None] * c1(pend);", "gk = np.where(j9 & ~BYT, gk + .25 * e9 * kk(k9), gk); Wg += (WS * e9 * kk(k9) * j9 * BYT)[:, None] * c1(pend);")
r("pend = np.where((im & learn)[:, None], pic, pend);", "pend = np.where((im & learn)[:, None], pic, pend); pk9 = np.where(im & learn, np.minimum(CAME, 1) ** FAINT, pk9);")
r("    global gb9, wt9, fedl\n", "    global gb9, wt9, fedl, pk9, Wg\n")
a = "e9 = -1 / 3 * hurt - (gb9 + gk * hurt); j9 = BEL & (a < 3); gb9 = np.where(j9, gb9 + .1 * e9, gb9); Wg += (WS * e9 * hurt * j9 * BYT)[:, None] * c1(px); gk = np.where(j9 & ~BYT, gk + .25 * e9 * hurt / 1.05,"
assert s.count(a) == 2; s = s.replace(a, "k9 = hurt * (np.minimum(CAME, 1) ** FAINT if KST else 1.); e9 = -1 / 3 * hurt - (gb9 + gk * k9); j9 = BEL & (a < 3); gb9 = np.where(j9, gb9 + .1 * e9, gb9); Wg += (WS * e9 * kk(k9) * j9 * BYT)[:, None] * c1(px); gk = np.where(j9 & ~BYT, gk + .25 * e9 * kk(k9),")
r("RN = 8; r3 = np.zeros((RN, M));", "RN = 8; CAME = np.zeros(n); r3 = np.zeros((RN, M));")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
