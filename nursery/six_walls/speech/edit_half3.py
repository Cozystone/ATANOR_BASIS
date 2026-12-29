import ast, os
f = 'half_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("im &= big > .3 * PNORM; _, s3 = beat(look, store_, np.zeros((n, 8), f32), fi, s2); s2 = mix(im, s3, s2)", """im &= big > .3 * PNORM; s3 = s2; O_ = np.zeros((n, 8), f32); lk2 = look.copy(); lk2[i, pl_] = pic
        for _ in range(IMGN):
            if IMGM == 2: _, s3 = beat(lk2, store_, O_, felt_ * 0 + np.concatenate([np.zeros(11), E4[3], [0, 0]]).astype(f32)[None], s3)      # she sees it before her
            _, s3 = beat(lk2 if IMGM == 2 else look, store_, O_, fi, s3)
        s2 = mix(im, s3, s2)""")
r("IMAGE, IMG, IMGE, IMGA =", "IMGN, IMGM = int(E('IMGN', 1)), int(E('IMGM', 1)); IMAGE, IMG, IMGE, IMGA =")
r("'no word at all']; G =", "'no word at all', 'no word, but it was in her hand and fed her once']; G =")
r("            for t in range(D + 1):\n                last = t == D; tb = od[:, [0, 4, 5]] if last else od[:, 1:4];", "            for t in range(D + 1 + (kd == 4)):\n                last = t == D + (kd == 4); once = kd == 4 and t == 0; tb = od[:, [0, 4, 5]] if last else od[:, [0, 2, 3]] if once else od[:, 1:4];")
r("lit = np.full(n, t == 0 and kd != 3);", "lit = np.full(n, t == 0 and kd < 3);")
r("a, pr = act(lg, u_); got = np.where(a < 3, tb[i, np.minimum(a, 2)], -1); fd = (kd == 2) & (got == feeds) & (not last);", "a, pr = act(lg, u_); a = (tb == X[:, None]).argmax(1) if once else a; got = np.where(a < 3, tb[i, np.minimum(a, 2)], -1); fd = np.full(n, True) if once else (kd == 2) & (got == feeds) & (not last);")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
