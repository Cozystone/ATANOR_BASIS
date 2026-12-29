import ast, os
f = 'load_np_try.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("trust at birth 1.2, size TG, 16)\n", "trust at birth 1.2, size TG, 16)      ... trust heard (the form he proposed at 07:34: two thoughts at a word said to her; the first, without it, leans the hand, the second, with it, is what she keeps)      ... trust heard swapfirst (from the middle of life on the neighbour's first thought, thing by thing)\n")
r("RULEE, BODYE, TRUST, TRS, TG =", "TRH, SWF = has('heard'), has('swapfirst'); RULEE, BODYE, TRUST, TRS, TG =")
r("& letin & ~TRUST)[:, None].astype(f32);", "& letin & (~TRUST | TRH))[:, None].astype(f32);")
r("~(TRUST & lamp) & (lamp", "~(TRUST & lamp & ~TRH) & (lamp")
r("    before = st; hrd = snd * ~DEAF", """    if TRH.any():
        port['LAMP'] = np.zeros((n, 1), f32); lgF, _ = beat(look, store, (snd * own[:, None] * ~DEAF[:, None]).astype(f32), felt, st)
        if SWF.any() and t >= T // 2: byt = np.empty((n, 3), f32); byt[i[:, None], o] = lgF[:, :3]; lgF = np.concatenate([np.where(SWF[:, None], byt[nb][i[:, None], o], lgF[:, :3]), np.where(SWF[:, None], lgF[nb][:, 3:], lgF[:, 3:])], 1)
    before = st; hrd = snd * ~DEAF""")
r("hk = hk * ~TRUST[:, None];", "hk = hk * ~TRUST[:, None]; lg = np.where((TRH & lamp)[:, None], lgF, lg) if TRH.any() else lg;")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
