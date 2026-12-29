import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
r("pic = pic / np.maximum(big, 1e-6)[:, None] * PNORM;", "pic = pic if FAINT else pic / np.maximum(big, 1e-6)[:, None] * PNORM;")
r("im &= big > .3 * PNORM;", "im &= big > IMGTHR * PNORM;")
r("IMGEND = E('IMGEND', 'hand');", "IMGEND = E('IMGEND', 'hand'); FAINT, IMGTHR = E('FAINT', '0') == '1', float(E('IMGTHR', .3));")
r("K2 = ['a word never heard before',", "K2 = ['a word never heard before, then the thing it is faintly like',")
r("X, Y = od[:, 0], od[:, 1]; st, Q, heeds = base[0], base[1].copy(), base[2]; held = np.zeros((n, 8), f32); felt_ = np.zeros((n, 17), f32); felt_[:, 11] = felt_[:, 15] = 1.; sto = np.full(n, .4, f32); pre = kd > 0", """X, Y = od[:, 0], od[:, 1]; st, Q, heeds = base[0], base[1].copy(), base[2]; held = np.zeros((n, 8), f32); felt_ = np.zeros((n, 17), f32); felt_[:, 11] = felt_[:, 15] = 1.; sto = np.full(n, .4, f32); pre = kd > 0
            if kd == 0:
                pz = (Rb @ cells(un(W12.mean(1)[new] - OFF()))[..., None])[..., 0]; z9 = np.einsum('nkd,nd->nk', us(LOOKS[thing]), us(pz)); z9 = np.where(IMAGE, z9.argmax(1), od[:, 0]); od = np.where(od == z9[:, None], od[:, :1], od); od[:, 0] = z9; X = od[:, 0]""")
r("       image: a word calls up", "       (FAINT=1: what comes to mind comes as faint as her memory of it is, and is felt as much less; IMGTHR: fainter than this it does not come at all)\n       image: a word calls up")
r("3 * gx[:, None]], 1)", "3 * (gx * (np.minimum(CAME, 1) if FAINT else 1))[:, None]], 1)")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
