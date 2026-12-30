# load_np_im2.py -> load_np_im3.py (12-30 08:37): what a telling is worth is learnt from nought (maker's two numbers); faint pictures are felt less; the thought is one function, used by life and by the exam at the end; 'forget'; 'unheard'
import ast, os
s = open('load_np_im2.py', encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:110], s.count(a)); s = s.replace(a, b)
r("IMGEND = E('IMGEND', 'rest');", "IMGEND = E('IMGEND', 'hand'); FAINT = int(E('FAINT', 4)); BYT, WS = has('bything'), float(E('WS', .8)); Wg, pk9 = np.zeros((n, 81)), np.ones(n); c1 = lambda x: (lambda q_: (q_[:, :, None] * q_[:, None, :]).reshape(len(q_), 81))(np.concatenate([us9(x), np.ones((len(x), 1))], 1) / 2 ** .5); wval = lambda x: (Wg * c1(x)).sum(1); kk_9 = lambda k_: k_ / (.05 + k_ * k_); FORG, UNHE = has('forget'), has('unheard'); FORG_ = FORG.any(); BB_ = [float(x) for x in E('BBORN', '0 0').split()];")
r("gwo = np.where(TRUSTM, 1.2, WBORN); gbase = np.full(n, .3);", "gwo = np.where(has('believes'), float(E('BBORN', '0 0').split()[0]), WBORN); gbase = np.full(n, float(E('BBORN', '0 0').split()[1]));")
# what is said to her does not reach her brain, only her ear's sheets
r("before = st; hrd = snd * ~DEAF[:, None] * letin[:, None];", "before = st; hrd = snd * ~DEAF[:, None] * letin[:, None]; hri = hrd; hrd = hrd * ~(UNHE & lamp)[:, None];")
r("port['LAMP'] = (lamp & ~DEAF & ~NOBR & letin & (~TRUST | TRH))[:, None].astype(f32);", "port['LAMP'] = (lamp & ~DEAF & ~NOBR & ~UNHE & letin & (~TRUST | TRH))[:, None].astype(f32);")
# the thought, one function
a = s.index("; pic = (Rq @ cells(hrd)[..., None])[..., 0]; big = "); b = s.index("    sto0 = store.copy(); uq = cells(felt[:, :8]); QE = lay(")
s = s[:a] + "\n        lg, st = callup(look, store, hri, lamp & letin, lg, st, True)\n" + s[b:]
r("er9 = felt[:, 16] / 3 - gwo; gwo = np.where(WORTH & ht9, gwo + WR * er9, gwo)", "er9 = felt[:, 16] / 3 - gwo * pk9; gwo = np.where(WORTH & ~BYT & ht9, gwo + WR * er9 * kk_9(pk9) * 1.05, gwo); Wg += (WS * (felt[:, 16] / 3 - wval(pnd_) * pk9) * kk_9(pk9) * (BYT & ht9))[:, None] * c1(pnd_)")
r("kk9 = ht9.astype(float);", "kk9 = ht9 * pk9;")
fn = '''def callup(look, store, hr, on, lg, st, live):      # what is said to her calls up the look of the thing it belongs to; she lives through it as if her own hand had reached it and it had fed her as much as tellings have been worth; then she acts
    global pnd_, wait_, pk9, gwo
    pic = (Rq @ cells(hr)[..., None])[..., 0]; big = np.sqrt((pic * pic).sum(1)); im = IMW & on & ~DEAF & (big > .3 * PNO); pic = pic / np.maximum(big, 1e-6)[:, None] * PNO
    if not im.any(): return lg, st
    O_ = np.zeros((n, 8), f32); s3 = st; cv9 = (us9(look) * us9(pic)[:, None]).sum(2) if IMGPL == 'seen' else np.zeros((n, 3)); at9, isv9 = cv9.argmax(1), cv9.max(1) > .8; qq0 = np.zeros(n, int) if IMGPL == 'order' else np.tile(IMR.randint(0, 3, N), M); gwo = np.where(BYT, wval(pic), gwo) if live else gwo; vx9 = np.where(BYT, wval(pic), gwo); gx9 = np.where(WORTH | TRUSTM, vx9, IMGK) * (np.minimum(big / PNO, 1) ** FAINT if FAINT else 1); sn9 = SEENO | ((WORTH | TRUSTM) & (np.abs(vx9) < .05))
    if live: pnd_ = np.where(im[:, None], pic, pnd_); pk9 = np.where(im, np.minimum(big / PNO, 1) ** FAINT, pk9); wait_ |= im
    for g_ in range(IMGSN):      # the thing is where it is seen; if it is nowhere in view, at each place once
        p_ = np.where(isv9, at9, (qq0 + g_) % 3); lk2 = look.copy(); lk2[i, p_] = pic; fi = np.concatenate([pic, E4_[p_], E4_[p_] if IMGA == 'own' else np.repeat(E4_[3][None], n, 0), 3 * gx9[:, None]], 1); lh, s3 = beat(np.where(sn9[:, None, None], lk2, look).astype(f32), store, O_, np.where(sn9[:, None], REST_, fi).astype(f32), s3)
    l3, s4 = beat(look, store, O_, REST_, s3); hd9 = isv9 & ~sn9 & (IMGEND == 'hand'); l3 = np.where(hd9[:, None], lh, l3); s3 = mixst(hd9, s3, s4)      # it lies before her: she acts from the thought itself; else she looks once more
    return np.where(im[:, None], l3, lg), mixst(im, s3, st)
PAY3 = np.array('''
r("PAY3 = np.array(", fn)
r("    for k, x in dict(belly=whole(store), eats=met == food,", "    if FORG_ and t >= T // 2: st = mixst(FORG, FR0, st)\n    for k, x in dict(belly=whole(store), eats=met == food,")
r("PAY3 = np.array([.3, 0., -.1], f32);", "FR0 = fresh(n); PAY3 = np.array([.3, 0., -.1], f32);")
# the exam at the end calls up too
r("lg = lg.astype(float); hd_ = ((np.concatenate(", "lg = callup(look, np.full(n, .3, f32) if h_ else store, y_, np.ones(n, bool), lg, _, False)[0] if Rq is not None else lg; lg = lg.astype(float); hd_ = ((np.concatenate(")
r("y_ = sn_[k] * ~DEAF[:, None]; port['LAMP'] = (~DEAF & ~NOBR)", "y_ = sn_[k] * ~DEAF[:, None]; port['LAMP'] = (~DEAF & ~NOBR & ~UNHE)"); r("(y_ * ~NOBR[:, None]).astype(f32), felt, st); port['LAMP'] = 0.;", "(y_ * ~(NOBR | UNHE)[:, None]).astype(f32), felt, st); port['LAMP'] = 0.;")
# whose calls the neighbour's answerer hears
r("k = WAYS.index(' '.join(q for q in WAYS[r].split(' ') if q not in ('twin', 'other', 'void',", "k0 = ' '.join(q for q in WAYS[r].split(' ') if q not in ('twin', 'other')); k = WAYS.index(k0) if k0 in WAYS else WAYS.index(' '.join(q for q in WAYS[r].split(' ') if q not in ('twin', 'other', 'void',")
r('"""\nimport os, sys, itertools', '''   ... image worth bything (12-30 08:52): what a telling is worth is laid over the look of the thing told of (81 cells, the ninth of a look is one), born nought; when her hand is on that thing it goes WS (.8) of the way to what she really got; felt: that, times how strongly the look came to mind to the power FAINT (4)
   ... image believes (12-30 08:37): what is felt with the called-up thing is what tellings have given more than not following gives: seat maker's two numbers, both nought at birth (BBORN='1.2 .3': born trusting), FAINT=2: a faint picture is felt as much less as it is faint, squared      ... forget: from the middle of life on all that her brain keeps is emptied after every look      ... unheard: what is said to her does not reach her brain, only the sheets of her ear
"""
import os, sys, itertools''')
ast.parse(s); open('load_np_im3.py.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace('load_np_im3.py.new', 'load_np_im3.py'); print('ok', len(s))
