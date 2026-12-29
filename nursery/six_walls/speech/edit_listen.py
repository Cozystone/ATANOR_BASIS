import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("PRICE=.02: what a word costs, in wholeness", """LISTEN=1 (12-30 07:25): LISTENING IS AN ACT, as reaching and speaking are.  When somebody makes a sound she lets it in or she does not; if not, it reaches neither her brain nor her hand (the sheet is written all the same).  How readily is read from her own inner 176 as it was the look before, 177 numbers for a sound said to her and 177 for any other, learnt by the same law as WHEN (step RL, .05), from her belly alone; born open (BL = 2: seven of eight let in)      ... othercore, swaphear: the neighbour's mind decides, all life or from the middle on      ... openears (always lets everything in)
PRICE=.02: what a word costs, in wholeness""")
r("LOTH, WISE = has('lothand'), has('wise');", "LISTEN, RL, OPENE = E('LISTEN') == '1', float(E('RL', .05)), has('openears'); wl, el = np.zeros((n, 2, 177)), np.zeros((n, 2, 177)); wl[:, :, 0] = float(E('BL', 2)); fp = np.zeros((n, 177)); fp[:, 0] = 1; LS = {}; LOTH, WISE = has('lothand'), has('wise');")
r("    before = st; hrd = snd * ~DEAF[:, None];", """    letin = np.ones(n, bool)
    if LISTEN:
        fu = np.where((OTHC | (SWH & (t >= T // 2)))[:, None], fp[nb], fp); ql = sg((np.where(lamp[:, None], wl[:, 0], wl[:, 1]) * fu).sum(1)); act_ = others & ~OPENE; letin = np.where(act_, rs.rand(n) < ql, True); el = GAM * LAM * el + ((letin - ql) * act_)[:, None, None] * np.stack([lamp, ~lamp], 1)[..., None] * fu[:, None]; fed_ = felt[:, 16] > 0
        for kk, mm in (('said to her, she has nothing', lamp & ~fed_), ('said to her, she is eating', lamp & fed_), ('any other sound', ~lamp & others)): LS.setdefault((kk, min(5, t // max(1, T // 6))), []).append((by(ql * mm), by(mm)))
    before = st; hrd = snd * ~DEAF[:, None] * letin[:, None];""")
r("port['LAMP'] = (lamp & ~DEAF & ~NOBR)[:, None].astype(f32); lg, st = beat(look, store,", "port['LAMP'] = (lamp & ~DEAF & ~NOBR & letin)[:, None].astype(f32); lg, st = beat(look, store,")
r("th += RT * d[:, None] * ea * learns[:, None];", "th += RT * d[:, None] * ea * learns[:, None]; wl += RL * d[:, None, None] * el * LISTEN; fp = f if FEEL == 'core' else fp;")
r("if HEEDF:\n    for m_, k in enumerate(WAYS): print(f'   heeds", "if LISTEN:\n    for m_, k in enumerate(WAYS): print(f'   listens, {k:22s} | ' + ' | '.join(kk + ' ' + ' '.join('%.2f' % (sum(x[0][m_] for x in LS[(kk, q_)]) / max(1, sum(x[1][m_] for x in LS[(kk, q_)]))) for q_ in range(6)) for kk in ('said to her, she has nothing', 'said to her, she is eating', 'any other sound')))\nif HEEDF:\n    for m_, k in enumerate(WAYS): print(f'   heeds")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
