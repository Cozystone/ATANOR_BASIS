import ast, os
f = 'half_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
# what is emptied is emptied at the very end of a look, what she has just called to mind too
r(" s2 = mix(FORGET, FR, s2) if FORGET.any() else s2; s2 = (np.where(NOCORE[:, None], 0, s2[0]).astype(f32), *s2[1:]) if NOCORE.any() else s2\n", "\n")
r("    return lg, s2, hk, hl\n", "    s2 = mix(FORGET, FR, s2) if FORGET.any() else s2; s2 = (np.where(NOCORE[:, None], 0, s2[0]).astype(f32), *s2[1:]) if NOCORE.any() else s2; return lg, s2, hk, hl\n")
r("else anything      tape: the same, but holds the last word said to her      lot: anything\n", "else anything      tape: the same, but holds the last word said to her      lot: anything      six: three things she can tell of whatever lies there without a brain (it has just fed me; I have just had it for nothing; it is what is being said), and learns from her belly how much each of them should draw her hand\n       ... void: from the middle of life on the sheet sound -> look is emptied at every look\n")
r("MINDLESS = RULE | TAPE | LOT;", "SIX, IVOID = has('six'), has('void'); MINDLESS = RULE | TAPE | LOT; w6, e6, b6 = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n); X6 = np.zeros((n, 3, 3));")
r("    if MINDLESS.any(): f_ =", """    if SIX.any(): sm = np.abs(look - felt_[:, None, :8]).sum(2) < 1e-3; fd_ = (felt_[:, 16] > 0)[:, None]; X6[:] = np.stack([sm & fd_, sm & ~fd_, hk], 1); lg = np.where(SIX[:, None], np.concatenate([(w6[:, :, None] * X6).sum(1), np.zeros((n, 1)) - 1], 1), lg)
    if MINDLESS.any(): f_ =""")
r("    heeds += RH * d[:, None] * eh;", "    dd = 10 * gain - b6; b6 += .01 * dd; w6 += .3 * dd[:, None] * e6 * SIX[:, None]; e6 = .72 * e6 + (X6 * (np.eye(4)[a][:, :3] - pr[:, :3])[:, None]).sum(2); Rq[IVOID] *= float(t < T // 2); heeds += RH * d[:, None] * eh;")
r("*(1) if", "*(1) if", 0) if False else None
r("* ~MUTE * ~MINDLESS;", "* ~MUTE * ~MINDLESS * ~SIX;")
r("base = (st, Q.copy(), heeds.copy());", "base = (st, Q.copy(), heeds.copy()); Rb = Rq.copy();")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
