import ast, os
f = 'half_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("       without a mind (they learn names", """       image: a word calls up the thing it belongs to.  At the same touches that write look -> sound (the ear's sheet) the other way is written too, sound -> look, by the same law; when somebody speaks to her, the look her own memory holds for that sound comes up, and she thinks once more as if that thing had just been put into her hand and had fed her (IMG, how much: 1 = as much as food).  Nothing is held for her: if she goes there later, her own brain's memory did it
       without a mind (they learn names""")
r("MINDLESS = RULE | TAPE | LOT", "MINDLESS = RULE | TAPE | LOT; IMAGE, IMG, IMGE, IMGA = has('image'), float(E('IMG', 1)), E('IMGE', 'any'), int(E('IMGA', 3)); Rq = np.zeros((n, 8, 81), f32)")
r("    global Q, held\n", "    global Q, held, Rq\n")
r("    lit = lamp_ & ~DEAF; held", """    if learn and IMAGE.any(): uy = cells(so); Rq = (Rq * .999 + ((felt_[:, :8] - (Rq @ uy[..., None])[..., 0]) * (.2 * (others & tch & ~lamp_))[:, None])[..., None] * uy[:, None]).astype(f32)
    im = IMAGE & lamp_ & ~DEAF
    if im.any():
        pic = (Rq @ cells(hear_)[..., None])[..., 0]; big = np.sqrt((pic * pic).sum(1)); pic = pic / np.maximum(big, 1e-6)[:, None] * PNORM; pl_ = np.tile(rs.randint(0, 3, N), M) if IMGE == 'any' else np.full(n, int(IMGE)); fi = np.concatenate([pic, E4[pl_], np.repeat(E4[IMGA][None], n, 0), np.full((n, 1), 3 * IMG)], 1).astype(f32); im &= big > .3 * PNORM; _, s3 = beat(look, store_, np.zeros((n, 8), f32), fi, s2); s2 = mix(im, s3, s2)
    lit = lamp_ & ~DEAF; held""")
r("LOOKS = lk[pk].astype(f32);", "LOOKS = lk[pk].astype(f32); PNORM = float(np.linalg.norm(LOOKS, axis=1).mean());")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
