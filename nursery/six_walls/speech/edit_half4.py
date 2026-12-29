import ast, os
f = 'half_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("im &= big > .3 * PNORM; s3 = s2; O_ = np.zeros((n, 8), f32); lk2 = look.copy(); lk2[i, pl_] = pic\n        for _ in range(IMGN):\n", "im &= big > .3 * PNORM; s3 = s2; O_ = np.zeros((n, 8), f32)\n        for g_ in range(IMGN):\n            p_ = (pl_ + g_) % 3; lk2 = look.copy(); lk2[i, p_] = pic; fi = np.concatenate([pic, E4[p_], np.repeat(E4[IMGA][None], n, 0), np.full((n, 1), 3 * IMG)], 1).astype(f32)      # one thought for a place\n")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
