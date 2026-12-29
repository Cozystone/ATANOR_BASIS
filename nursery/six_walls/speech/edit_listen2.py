import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("      ... openears (always lets everything in)\n", """      ... openears (always lets everything in)
       LISTEN=2: the same, but she thinks first without the sound (she knows what her hand has just met), decides, and only then hears it or not: two thoughts in a look when somebody makes a sound      ONLYLIT=1: the question comes up only when she is spoken to
""")
r("LISTEN, RL, OPENE = E('LISTEN') == '1',", "LISTEN, TWOT, ONLYL, RL, OPENE = E('LISTEN', '0') != '0', E('LISTEN') == '2', E('ONLYLIT') == '1',")
r("fu = np.where((OTHC | (SWH & (t >= T // 2)))[:, None], fp[nb], fp);", """if TWOT: port['LAMP'] = np.zeros((n, 1), f32); lgA, stA = beat(look, store, (snd * own[:, None] * ~DEAF[:, None] * ~NOBR[:, None]).astype(f32), felt, st); fp = np.concatenate([np.ones((n, 1)), np.clip((stA[0] - hm) / np.sqrt(hv + 1e-4), -3, 3) * (3 / 176) ** .5], 1)
        fu = np.where((OTHC | (SWH & (t >= T // 2)))[:, None], fp[nb], fp);""")
r("act_ = others & ~OPENE;", "act_ = others & ~OPENE & (lamp | (not ONLYL));")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
