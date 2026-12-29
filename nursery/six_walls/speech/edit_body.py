import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("... ruleear (a rule of one line instead of her mind: lets it in when her last touch did not feed her)\n", "... ruleear (a rule of one line instead of her mind: lets it in when her last touch did not feed her)      ... bodyear (the same learning, but from six numbers of the body instead of her inner 176: one, belly, fed now, touching, called lately, tried lately)\n")
r("RULEE = has('ruleear');", "RULEE, BODYE = has('ruleear'), has('bodyear');")
r("ql = sg((np.where(lamp[:, None], wl[:, 0], wl[:, 1]) * fu).sum(1));", "tc_ = (np.abs(felt[:, :8]).sum(1) > 0) * 1.; b6 = np.zeros((n, 177)); b6[:, :6] = np.stack([np.ones(n), 4 * (store - .5), 2. * (felt[:, 16] > 0) - 1, 1 - 2 * tc_, 2 * called / (1 + called) - 1, touched / 5 - 1], 1); fu = np.where(BODYE[:, None], b6, fu); ql = sg((np.where(lamp[:, None], wl[:, 0], wl[:, 1]) * fu).sum(1));")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
