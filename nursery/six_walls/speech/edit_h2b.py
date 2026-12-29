import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
r("IMG, IMGE, IMGA = has('image'), float(E('IMG', 1)), E('IMGE', 'any'), int(E('IMGA', 3));", "IMG, IMGE, IMGA = has('image'), float(E('IMG', 1)), E('IMGE', 'any'), E('IMGA', 'own'); IMGEND = E('IMGEND', 'hand');")
r("p_ = (pl_ + g_) % 3; lk2 = look.copy();", "p_ = np.where(isv, at_, (pl_ + g_) % 3); lk2 = look.copy();")
r("np.repeat(E4[IMGA][None], n, 0), 3 * gx[:, None]], 1)", "E4[p_] if IMGA == 'own' else np.repeat(E4[int(IMGA)][None], n, 0), 3 * gx[:, None]], 1)")
r("np.repeat(E4[IMGA][None], n, 0), np.full((n, 1), 3 * IMG)], 1).astype(f32); im &=", "E4[pl_], np.full((n, 1), 3 * IMG)], 1).astype(f32); cv = (us(look) * us(pic)[:, None]).sum(2); at_, isv = cv.argmax(1), cv.max(1) > .8; im &=")
r("port['LAMP'] = (sn & SEENLAMP).astype(f32)[:, None]; _, s3 = beat(", "port['LAMP'] = (sn & SEENLAMP).astype(f32)[:, None]; lh, s3 = beat(")
r("        if FIRST: l3, s3 = beat(look, store_, O_, REST, s3); lg = np.where(im[:, None], l3, lg)", "        if FIRST: l3, s4 = beat(look, store_, O_, REST, s3); hd = isv & ~sn & (IMGEND == 'hand'); l3 = np.where(hd[:, None], lh, l3); s3 = mix(hd, s3, s4); lg = np.where(im[:, None], l3, lg)")
r("       image: a word calls up", "       (08:23: the thing is felt to be where it is seen, and if it is nowhere in view at each place once; it is HER OWN HAND that reached it (IMGA=own; 3: it came while she lay still, the first form, and then she lies still); if it lies before her she acts from that very thought, else she looks once more)\n       image: a word calls up")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
