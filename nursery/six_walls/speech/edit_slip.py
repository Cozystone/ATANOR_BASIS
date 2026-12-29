import ast, os
f = 'load_np_try.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("SURE=.05 (seat maker's sheet,", "HANDSLIP=.3 (a home where the touch of this moment does not tell whether she knows where the food is): her hand lands on another of the three so often, and she feels what it landed on; such a slip covers nothing      LUREANY=1: the wrong name comes at any moment while the food is where she last ate it, not only while she is eating      ... SURE=.05 (seat maker's sheet,")
r("th_ = np.where(a < 3, o[i, np.minimum(a, 2)], -1); e = np.where((a < 3) & under[i, np.maximum(th_, 0)], 3, a);", "ag = np.where((a < 3) & one(HSL), (a + 1 + np.tile(rs.randint(0, 2, N), M)) % 3, a) if HSL else a; th_ = np.where(a < 3, o[i, np.minimum(ag, 2)], -1); e = np.where((a < 3) & under[i, np.maximum(th_, 0)], 3, ag);")
r("miss = (met >= 0) & (met != food) & ~moved", "miss = (met >= 0) & (ag == a) & (met != food) & ~moved")
r("islure = (met == food) & ~moved & (near > 0)", "knows = (knows | (met == food)) & ~moved; islure = (knows if LANY else met == food) & ~moved & (near > 0)")
r("TRH, SWF = has('heard'), has('swapfirst');", "TRH, SWF = has('heard'), has('swapfirst'); HSL, LANY, knows = float(E('HANDSLIP', 0)), E('LUREANY') == '1', np.zeros(n, bool);")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
