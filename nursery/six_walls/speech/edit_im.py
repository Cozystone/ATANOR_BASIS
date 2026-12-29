import ast, os
f = 'load_np_try.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("      ... trust heard swapfirst (from the middle", "      ... image (half_np.py, 12-30 08:05: a word said to her calls up the look her own ear has for that sound, from a second sheet written at the same touches by the same law, sound -> look; she lives through it as if it had just been put into her hand and had fed her, once for each of the three places (IMGK times as much as food), then looks again and acts.  No pull on her hand: use with noheed.  imvoid: that sheet is emptied from the middle of life on)      ... trust heard swapfirst (from the middle")
r("TRF = has('followed');", "IMW, IMV, IMGK, Rq = has('image'), has('imvoid'), float(E('IMGK', 1)), np.zeros((n, 8, 81), f32) if any('image' in w_.split(' ') for w_ in WAYS) else None; REST_ = np.zeros((n, 17), f32); REST_[:, 11] = REST_[:, 15] = 1.; PNO = float(np.linalg.norm(eye(np.array([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])), axis=1).mean()); E4_ = np.eye(4, dtype=f32); TRF = has('followed');")
r("port['LAMP'] = 0.; tch = (np.abs(felt[:, :8]).sum(1) > 0).astype(float); uq = cells(felt[:, :8]);", """port['LAMP'] = 0.; tch = (np.abs(felt[:, :8]).sum(1) > 0).astype(float); uq = cells(felt[:, :8])
    if Rq is not None:
        uy = cells(snd); Rq = (Rq * KQ_ + ((felt[:, :8] - (Rq @ uy[..., None])[..., 0]) * (FQ_ * others * tch * ~lamp)[:, None])[..., None] * uy[:, None]).astype(f32); Rq[IMV] *= float(t < T // 2); pic = (Rq @ cells(hrd)[..., None])[..., 0]; big = np.sqrt((pic * pic).sum(1)); im = IMW & lamp & ~DEAF & letin & (big > .3 * PNO); pic = pic / np.maximum(big, 1e-6)[:, None] * PNO
        if im.any():
            O_ = np.zeros((n, 8), f32); s3 = st
            for g_ in range(3): _, s3 = beat(look, store, O_, np.concatenate([pic, np.repeat(E4_[g_][None], n, 0), np.repeat(E4_[3][None], n, 0), np.full((n, 1), 3 * IMGK)], 1).astype(f32), s3)
            l3, s3 = beat(look, store, O_, REST_, s3); lg = np.where(im[:, None], l3, lg); st = mixst(im, s3, st)
    uq = cells(felt[:, :8]);""")
ast.parse(s); open('load_np_im.py', 'w', encoding='utf-8', newline='\n').write(s); print('ok')
