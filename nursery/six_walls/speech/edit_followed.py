import ast, os
f = 'load_np_try.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("      ... trust heard swapfirst (from the middle", "      ... trust followed (his mend, 07:40: of the two thoughts she keeps the one that heard only if her hand went to the thing the ear pulled to most; a word she did not follow stays nowhere)      ... trust heard swapfirst (from the middle")
r("TRH, SWF = has('heard'), has('swapfirst');", "TRF = has('followed'); TRH, SWF = has('heard') | TRF, has('swapfirst'); mixst = lambda m_, A_, B_: tuple({q: mixst(m_, (x[q],), (y[q],))[0] for q in x} if isinstance(x, dict) else np.where(m_.reshape(-1, *[1] * (x.ndim - 1)), x, y).astype(x.dtype) for x, y in zip(A_, B_));")
r("lgF, _ = beat(look, store,", "lgF, stF = beat(look, store,")
r("tch = (np.abs(felt[:, :8]).sum(1) > 0).astype(float); j = lg[:, :3].argmax(1);", "st = mixst(~(TRF & lamp) | (a == kc.argmax(1)), st, stF) if TRF.any() else st; tch = (np.abs(felt[:, :8]).sum(1) > 0).astype(float); j = lg[:, :3].argmax(1);")
a = "fu = np.where(BODYE[:, None], b6, fu);"; r(a, "b6 = np.where((OTHC | (SWH & (t >= T // 2)))[:, None], b6[nb], b6); " + a)
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
