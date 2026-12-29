"""load_np_im.py -> load_np_im2.py: where the thing called to mind is felt to be, and how much what is told is worth"""
import ast, re
s = open('load_np_im.py', encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
r("REST_ = np.zeros((n, 17), f32);", "IMGPL, IMGSN, WR, WBORN = E('IMGPL', 'seen'), int(E('IMGSN', 3)), float(E('WR', .2)), float(E('WBORN', 0)); WORTH, SEENO, TRUSTM = has('worth'), has('seen'), has('believes'); gwo = np.where(TRUSTM, 1.2, WBORN); gbase = np.full(n, .3); pnd_ = np.zeros((n, 8), f32); wait_ = np.zeros(n, bool); IMR = np.random.RandomState(SEED + 31); us9 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01); GKR = []; REST_ = np.zeros((n, 17), f32);")
i = s.index("            O_ = np.zeros((n, 8), f32); s3 = st\n"); j = s.index("            l3, s3 = beat(look, store, O_, REST_, s3);")
s = s[:i] + """            O_ = np.zeros((n, 8), f32); s3 = st; cv9 = (us9(look) * us9(pic)[:, None]).sum(2) if IMGPL == 'seen' else np.zeros((n, 3)); at9, isv9 = cv9.argmax(1), cv9.max(1) > .8; qq0 = np.zeros(n, int) if IMGPL == 'order' else np.tile(IMR.randint(0, 3, N), M); gx9 = np.where(WORTH | TRUSTM, gwo, IMGK); sn9 = SEENO | ((WORTH | TRUSTM) & (np.abs(gx9) < .05)); pnd_ = np.where(im[:, None], pic, pnd_); wait_ |= im
            for g_ in range(IMGSN):      # the thing is where it is seen; if it is nowhere in view, at each place once
                p_ = np.where(isv9, at9, (qq0 + g_) % 3); lk2 = look.copy(); lk2[i, p_] = pic; fi = np.concatenate([pic, E4_[p_], np.repeat(E4_[3][None], n, 0), 3 * gx9[:, None]], 1); _, s3 = beat(np.where(sn9[:, None, None], lk2, look).astype(f32), store, O_, np.where(sn9[:, None], REST_, fi).astype(f32), s3)
""" + s[j:]
r("Rq[IMV] *= float(t < T // 2);", """Rq[IMV] *= float(t < T // 2); lf9 = felt[:, :8]; ht9 = (tch > 0) & (us9(lf9) * us9(pnd_)).sum(1).__gt__(.8) & wait_; er9 = felt[:, 16] / 3 - gwo; gwo = np.where(WORTH & ht9, gwo + WR * er9, gwo)
        if TRUSTM.any(): kk9 = ht9.astype(float); jj9 = TRUSTM & wait_ & (tch > 0); ee9 = felt[:, 16] / 3 - (gbase + gwo * kk9); gbase = np.where(jj9, gbase + .1 * ee9, gbase); gwo = np.where(jj9, gwo + .25 * ee9 * kk9 / (.05 + kk9 * kk9), gwo)
        wait_ &= ~((tch > 0) & (ht9 | TRUSTM)); GKR.append(gwo.reshape(M, N).mean(1)) if (t + 1) % (T // 6) == 0 else None;""")
s = s.rstrip('\n') + "\nif Rq is not None and (WORTH | TRUSTM).any(): print('what a telling is worth to her, part by part: ' + ' | '.join(f\"{k} {' '.join('%.2f' % x[m_] for x in GKR)} (lowest tenth, middle, highest at the end {' '.join('%.2f' % v for v in np.sort(gwo.reshape(M, N)[m_])[[N // 10, N // 2, -1 - N // 10]])})\" for m_, k in enumerate(WAYS) if 'worth' in k or 'believes' in k))\n"
r("... trust heard swapfirst (from the middle", "... image worth (what is felt with it is what tellings have been worth so far: one number, nought at birth, a fifth of the way at each touch of the thing she was told of; while it is nought only the look comes)      ... image believes (the maker's trust.py: born 1.2 and .3, steps .25 and .1)      ... image seen (only the look, for ever)      IMGPL=seen: the thing is felt to be where it is seen; order: always the three places one after the other (first form, 08:05)      ... trust heard swapfirst (from the middle")
ast.parse(s); open('load_np_im2.py', 'w', encoding='utf-8', newline='\n').write(s); print('ok')
s = open('load_np_im2.py', encoding='utf-8').read()
r("told_now = lamp & ~isunder & ~wasl;", "told_now = lamp & ~isunder & ~wasl; TAL_t.append((told_now.copy(), a.copy(), (met == food).copy(), sto0.copy())) if t >= T // 2 else None;")
r("REST_ = np.zeros((n, 17), f32);", "TAL_t = []; REST_ = np.zeros((n, 17), f32);")
i = s.index("        uy = cells(snd); Rq = (Rq * KQ_"); 
s = s.replace("    uq = cells(felt[:, :8]); QE = lay(", "    sto0 = store.copy(); uq = cells(felt[:, :8]); QE = lay(", 1)
s = s.rstrip('\n') + """
TT = [np.concatenate([x[j] for x in TAL_t]) for j in range(4)]; WW = np.tile(np.repeat(np.arange(M), N), len(TAL_t))
for lo, hi, nm in ((0, .5, 'belly under .5'), (.5, .75, '.5 to .75'), (.75, 1.1, 'over .75')): print(f'told of a thing she can have at once, second half of life, {nm}: how often, goes to it, rests, goes elsewhere | ' + ' | '.join((lambda k: f"{WAYS[m_]} {k.sum()} {TT[2][k].mean():.2f} {(TT[1][k] == 3).mean():.2f} {((TT[1][k] < 3) & ~TT[2][k]).mean():.2f}" if k.sum() > 5 else f'{WAYS[m_]} -')(TT[0] & (WW == m_) & (TT[3] >= lo) & (TT[3] < hi)) for m_ in range(M)))
"""
ast.parse(s); open('load_np_im2.py', 'w', encoding='utf-8', newline='\n').write(s); print('ok, tally')
s = open('load_np_im2.py', encoding='utf-8').read()
r("            l3, s3 = beat(look, store, O_, REST_, s3); lg = np.where(im[:, None], l3, lg)", """            if IMGEND == 'hand': l4, s4 = lh, s3
            fe9 = REST_ if IMGEND in ('rest', 'hand') else np.zeros((n, 17), f32); l3, s3 = beat(look, store, O_, fe9, s3)
            if IMGEND == 'hand': l3 = np.where(isv9[:, None], l4, l3); s3 = mixst(isv9, s4, s3)      # it lies before her: she acts from the thought itself, it is as if she had it in her hand; nothing more is thought
            lg = np.where(im[:, None], l3, lg)""")
r("1); _, s3 = beat(np.where(sn9", "1); lh, s3 = beat(np.where(sn9")
r("TAL_t = [];", "TAL_t = []; IMGEND = E('IMGEND', 'rest');")
ast.parse(s); open('load_np_im2.py', 'w', encoding='utf-8', newline='\n').write(s); print('ok, end')
s = open('load_np_im2.py', encoding='utf-8').read()
r("fi = np.concatenate([pic, E4_[p_], np.repeat(E4_[3][None], n, 0), 3 * gx9[:, None]], 1)", "fi = np.concatenate([pic, E4_[p_], E4_[p_] if IMGA == 'own' else np.repeat(E4_[3][None], n, 0), 3 * gx9[:, None]], 1)")
r("TAL_t = [];", "TAL_t = []; IMGA = E('IMGA', 'own');")
ast.parse(s); open('load_np_im2.py', 'w', encoding='utf-8', newline='\n').write(s); print('ok, her own reach')
s = open('load_np_im2.py', encoding='utf-8').read()
import re
m = [x.start() for x in re.finditer(r"st = beat\(|lg, st = |, st = beat", s)]; print('thinking at', m, [s[j:j + 90] for j in m][:6])
