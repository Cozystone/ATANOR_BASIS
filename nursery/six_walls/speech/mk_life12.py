"""mk_life12.py (12-30 11:45 KST, speech): kinds_life11.py -> kinds_life12.py.   ONE SHEET INSTEAD OF TWO (the founder's word of 11:32: no part too many).
words      sheet   : the ear's sheet (a sound -> a look) is taken out ; the sheet by which she guesses what a thing will be called and feel like is made as the ear's own sheet is (a look by itself, 81 cells ; .999 stays of it a look ; a new thing is written wholly, a known one a fifth), and is read backwards when she is called: asked to and fro a few times, which look does this sound belong to
           heed    : what it is worth to be told is one number, not a sheet of 81
           nocall  : a ruler: a call is heard and moves nothing"""
s = open('kinds_life11.py', encoding='utf-8').read()
def one(a, b, c=1):
    global s; assert s.count(a) == c, (s.count(a), a[:110]); s = s.replace(a, b)
one("TRUE_ = has('true');", "TRUE_ = has('true'); SHEET, HEED, NOCALL = has('sheet'), has('heed'), has('nocall'); SH = SHEET.any();")
one("REST = np.zeros((n, 17), f32);", """B.update(Q=np.zeros((n, 9, 81), f32))
def settle(Q, y, turns=5):      # which look does this sound belong to ?
    P = np.einsum('nqc,nq->nc', Q[:, :8], y).reshape(-1, 9, 9); P = (P + P.transpose(0, 2, 1)) / 2; D_, l = P[:, :8, :8], P[:, :8, 8]; lam = np.linalg.norm(D_, axis=(1, 2))[:, None]; z = un1(l + 1e-6)
    for _ in range(turns): z = un1(np.einsum('nij,nj->ni', D_, z) + l + lam * z)
    return z, (np.einsum('nqc,nc->nq', Q[:, :8], c1(z)) * y).sum(1)
seep = lambda x: np.where(SHEET[:, None], x, see(x)).astype(f32) if SH else see(x)      # a picture off the one sheet is already as she sees
cw = lambda p: np.where(HEED[:, None], (np.arange(81) == 80) * 1., c1(p)) if HEED.any() else c1(p)
REST = np.zeros((n, 17), f32);""")
one("firm = np.clip(call[:, 8], 0, 1.2); pic = call[:, :8] / np.maximum(firm, .3)[:, None]", """firm = np.clip(call[:, 8], 0, 1.2); pic = call[:, :8] / np.maximum(firm, .3)[:, None]
    if SH: pz, fz = settle(B['Q'], y / 1.4); firm = np.where(SHEET, np.clip(fz, 0, 1.2), firm); pic = np.where(SHEET[:, None], pz, pic)""")
one("p = see(B['pend']); hit", "p = seep(B['pend']); hit")
one("(B['W'] * c1(p)).sum(1) * B['pk']; B['W'] = B['W'] + (WS * e * kk(B['pk']) * hit)[:, None] * c1(p)", "(B['W'] * cw(p)).sum(1) * B['pk']; B['W'] = B['W'] + (WS * e * kk(B['pk']) * hit)[:, None] * cw(p)")
one("p = see(pic); k = np.minimum(firm, 1) ** 4; gk = (B['W'] * c1(p)).sum(1)", "p = seep(pic); k = np.minimum(firm, 1) ** 4; gk = (B['W'] * cw(p)).sum(1)")
one("im = lamp & (firm > .3)", "im = lamp & (firm > .3) & ~NOCALL")
one("bk -= zh * (zh * bk).sum(1, keepdims=True); A_ =", """
        if SH:
            u_ = c1(zh); pr_ = np.einsum('nqc,nc->nq', B['Q'], u_); es = (want - pr_) * hear; Qm = B['Q'].reshape(n, 9, 9, 9); c_ = np.concatenate([zh, np.ones((n, 1))], 1) / 2 ** .5; bs = np.einsum('nq,nqjk,nk->nj', es, Qm + Qm.transpose(0, 1, 3, 2), c_)[:, :8] / 2 ** .5; bk = np.where(SHEET[:, None], bs, bk)
            kn_ = np.where(w, np.clip((pr_[:, :8] * y / 1.4).sum(1), 0, 1), 1 - np.minimum(np.abs(es[:, 8]) / 1.4, 1)); B['Q'] = (B['Q'] + ((.2 + .8 * (1 - kn_)) * (SHEET & gs))[:, None, None] * es[:, :, None] * u_[:, None]).astype(f32)
        bk -= zh * (zh * bk).sum(1, keepdims=True); A_ =""")
one("g = (.2 + .8 * (1 - np.minimum(firm, 1))) * w; B['R'] =", "B['Q'] = B['Q'] * f32(.999); g = (.2 + .8 * (1 - np.minimum(firm, 1))) * w * ~SHEET; B['R'] =")
one("R=np.zeros((n, 9, 81), f32), W=B['W'] if KEEPW", "R=np.zeros((n, 9, 81), f32), Q=np.zeros((n, 9, 81), f32), W=B['W'] if KEEPW")
s = s.replace('klife11_', 'klife12_'); open('kinds_life12.py', 'w', encoding='utf-8').write(s); import ast; ast.parse(s); print('parsed')
