import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("PRICE=.02: what a word costs, in wholeness", """HEEDF=1 (the lead, 06:55): HOW MUCH SHE HEEDS A SOUND IS DECIDED BY HER OWN MIND: 177 numbers over her inner 176, the same feelings that decide when to speak, nought at birth, learnt by the same law (step RHF, 1).  No lamp in it at all: any sound, whoever makes it.   ... othercore (what decides the heeding is the neighbour's mind, all life)      ... swaphear (from the middle of life on the neighbour's)      ... swapboth (from the middle on both, when to speak and how much to heed)
PRICE=.02: what a word costs, in wholeness""")
r("RT, PRICE,", "HEEDF, RHF, OTHC, SWH, SWB = E('HEEDF') == '1', float(E('RHF', 1)), has('othercore'), has('swaphear', 'swapboth'), has('swapboth'); wh, ewh = np.zeros((n, 177)), np.zeros((n, 177)); nb = np.arange(n).reshape(M, N); nb = np.roll(nb, 1, 1).ravel(); HS = {}; RT, PRICE,")
r("lb = np.stack([lamp, ~lamp], 1) * 1. if HEEDS == 2 else np.ones((n, 1)); lg = lg.copy(); lg[:, :3] += (gh * lb).sum(1)[:, None] * hk; pr =", """lb = np.stack([lamp, ~lamp], 1) * 1. if HEEDS == 2 else np.ones((n, 1)); lg = lg.copy()
    if HEEDF:
        f = feels(st[0], tch); hk = heed(i, look, hrd) * (EAR & ~NOHEED)[:, None]; oth = OTHC | (SWH & (t >= T // 2)); fh = np.where(oth[:, None], f[nb], f); hd = (fh * wh).sum(1); lg[:, :3] += hd[:, None] * hk; ate_ = felt[:, 16] > 0
        for kk, mm in (('said to her', lamp), ('rings, after food', ~lamp & others & (said < 3) & ate_), ('rings, after nothing', ~lamp & others & (said < 3) & ~ate_ & (tch > 0)), ('means nothing', ~lamp & (said >= 3)), ('her own voice', own)): HS.setdefault((kk, min(5, t // max(1, T // 6))), []).append((by(hd * mm), by(mm)))
    else: lg[:, :3] += (gh * lb).sum(1)[:, None] * hk
    pr =""")
r("f = feels(st[0], tch); Vv = (f * ph).sum(1);", "f = feels(st[0], tch) if not HEEDF else np.where((SWB & (t >= T // 2))[:, None], f[nb], f); Vv = (f * ph).sum(1);")
r("gh += RH * d[:, None] * eh;", "gh += RH * d[:, None] * eh; ex_ = (hk * (np.eye(4)[a][:, :3] - pr[:, :3])).sum(1)[:, None]; wh += RHF * d[:, None] * ewh * HEEDF; ewh = GAM * LAM * ewh + ex_ * fh if HEEDF else ewh;")
r("lg[:, :3] += gh[:, :1] * heed(i, look, y_) * (EAR & ~NOHEED)[:, None];", "hd_ = ((np.concatenate([np.ones((n, 1)), np.clip((_[0] - hm) / np.sqrt(hv + 1e-4), -3, 3) * (3 / 176) ** .5], 1)) * wh).sum(1)[:, None] if HEEDF else gh[:, :1]; lg[:, :3] += hd_ * heed(i, look, y_) * (EAR & ~NOHEED)[:, None];")
r("if nf < 9: print('the numbers of when'", "if HEEDF:\n    for m_, k in enumerate(WAYS): print(f'   heeds, {k:24s} | ' + ' | '.join(kk + ' ' + ' '.join('%.1f' % (sum(x[0][m_] for x in HS[(kk, q_)]) / max(1, sum(x[1][m_] for x in HS[(kk, q_)]))) for q_ in range(6)) for kk in ('said to her', 'rings, after food', 'rings, after nothing', 'means nothing', 'her own voice')))\nif nf < 9: print('the numbers of when'")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
