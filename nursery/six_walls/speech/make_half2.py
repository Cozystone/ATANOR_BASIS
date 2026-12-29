"""half_np.py -> half2_np.py (the queue that runs keeps the first one)"""
import ast
s = open('half_np.py', encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
r('''       ... void: from the middle''', '''       image seen: only its look comes up (once at each place before her), nothing is felt      image worth: what is felt with it is what tellings have been worth so far, one number, nought at birth (then only the look comes): when her hand is next on the thing she was told of, that number goes a fifth of the way to what she then really got
       image flat: it is felt, but gives nothing, for ever (what a worth of nought would be if it were felt)
       LIE=p: so many of the words he says are the name of a thing that is not the food
       ... void: from the middle''')
r("IVOID = has('six'), has('void');", "IVOID = has('six'), has('void'); SEEN, WORTH, FLAT = has('seen'), has('worth'), has('flat'); LIE = float(E('LIE', 0)); WR = float(E('WR', .2)); gk = np.zeros(n); pend = np.zeros((n, 8), f32); SEENLAMP = E('SEENLAMP', '0') == '1';")
r("    im = IMAGE & lamp_ & ~DEAF\n", """    im = IMAGE & lamp_ & ~DEAF; global gk, pend, CAME
    if learn and WORTH.any():
        lf = felt_[:, :8]; c_ = (lf * pend).sum(1) / np.maximum(np.sqrt((lf * lf).sum(1) * (pend * pend).sum(1)), 1e-6); hit_ = tch & (c_ > .8); gk = gk + WR * (felt_[:, 16] / 3 - gk) * hit_; pend = pend * ~hit_[:, None]
    gx = np.where(WORTH, gk, np.where(SEEN | FLAT, 0., IMG)); sn = SEEN | (WORTH & (np.abs(gk) < .05))      # sn: nothing is felt, only its look comes
""")
r("im &= big > .3 * PNORM; s3 = s2;", "im &= big > .3 * PNORM; CAME = big / PNORM; pend = np.where((im & learn)[:, None], pic, pend); s3 = s2;")
r("np.full((n, 1), 3 * IMG)], 1).astype(f32)      # one thought for a place\n", "3 * gx[:, None]], 1).astype(f32); fi = np.where(sn[:, None], REST, fi)      # one thought for a place\n")
r("_, s3 = beat(lk2 if IMGM == 2 else look, store_, O_, fi, s3)", "port['LAMP'] = (sn & SEENLAMP).astype(f32)[:, None]; _, s3 = beat(np.where(sn[:, None, None] | (IMGM == 2), lk2, look).astype(f32), store_, O_, fi, s3); port['LAMP'] = 0.")
r("moved = fed & one(HAZ);", "moved = fed & one(HAZ); lie_ = one(LIE); oth_ = same(rs.randint(1, KT, N)) if LIE else None;")
r("tell = np.where(ans if CALL else moved, food, -1);", "tell = np.where(ans if CALL else moved, food, -1); tell = np.where((tell >= 0) & lie_, (tell + oth_) % KT, tell) if LIE else tell;")
r("print('the word first, the thing later:", """if WORTH.any(): print('what a telling is worth to her at the end: ' + ' | '.join(f"{k} {np.sort(gk.reshape(M, N)[m_])[[N // 10, N // 2, -1 - N // 10]].round(2).tolist()}" for m_, k in enumerate(WAYS) if 'worth' in k))
print('the word first, the thing later:""")
# the breaker's three places, asked by the lead (08:06): a word never heard; two names one after the other; a thing that has just done nothing, or harm, and is then named
r("json.dump(dict(ways=WAYS, res=res.tolist(),", """K2 = ['a word never heard before', 'two names, the other thing first', 'it had just given nothing, then its name', 'it had just harmed her, then its name', 'it had just harmed her, no word']; D2 = [0, 1, 4]; r2 = np.zeros((len(K2), len(D2), M, 2)); came = np.zeros((2, M, 2)); new = same(rs.rand(N, 12).argsort(1)); isn = (new[:, :, None] == word[:, None, :]).any(2); new = new[i, isn.argmin(1)]
for kd in range(len(K2)):
    for di, D in enumerate(D2):
        for g in range(G):
            od = same(rq.rand(N, KT).argsort(1)); X, Y = od[:, 0], od[:, 1]; st, Q, heeds = base[0], base[1].copy(), base[2]; held = np.zeros((n, 8), f32); felt_ = np.zeros((n, 17), f32); felt_[:, 11] = felt_[:, 15] = 1.; sto = np.full(n, .4, f32); pre = kd > 0
            for t in range(pre + D + 1):
                last = t == pre + D; first = pre and t == 0; touch = first and kd > 1; tb = od[:, [0, 4, 5]] if touch else od[:, [0, 1, 5]] if last and kd == 1 else od[:, [0, 4, 5]] if last else od[:, [2, 3, 4]] if kd == 1 else od[:, 1:4]; pl = same(rq.rand(N, 3).argsort(1)); tb = tb[i[:, None], pl]; u_ = np.tile(rq.rand(N), M)
                now_ = t == pre and kd < 4; lit = np.full(n, now_ or (first and kd == 1)); sd = np.where(lit, new if kd == 0 else word[i, Y] if first else word[i, X], -1); L_ = LOOKS[thing[i[:, None], tb]]; CAME = np.zeros(n); lg, st, _, _ = look_at(L_, sto, sd, lit, felt_, st, u_, None, False); a, pr = act(lg, u_)
                if now_ and kd in (0, 2): j_ = int(kd == 2); came[j_, :, 0] += by(CAME); came[j_, :, 1] += by(CAME > .3)
                a = (tb == X[:, None]).argmax(1) if touch else a; got = np.where(a < 3, tb[i, np.minimum(a, 2)], -1); val = -1. if kd > 2 else 0.; felt_ = np.concatenate([np.where((a < 3)[:, None], L_[i, np.minimum(a, 2)], 0.), E4[a], E4[a], np.full((n, 1), val if touch else 0.)], 1).astype(f32)
            r2[kd, di, :, 0] += by(got == X) / N / G; r2[kd, di, :, 1] += by(got == Y) / N / G
print('to be broken; looks between the word and the thing ' + ' '.join(str(x) for x in D2) + ': goes to it (and, two names: to the other thing) | how strongly a look comes to mind for a word never heard and for a known one, share of words at which one comes')
for m_, k in enumerate(WAYS): print(f"{k:8s} | " + ' | '.join(K2[kd] + ' ' + ' '.join(f2(r2[kd, di, m_, 0]) + ('/' + f2(r2[kd, di, m_, 1]) if kd == 1 else '') for di in range(len(D2))) for kd in range(len(K2))) + (f" | {came[0, m_, 0] / N / G / 3:.2f} {came[1, m_, 0] / N / G / 3:.2f} , {came[0, m_, 1] / N / G / 3:.2f} {came[1, m_, 1] / N / G / 3:.2f}" if 'image' in k else ''), flush=True)
json.dump(dict(ways=WAYS, res=res.tolist(), r2=r2.tolist(), gk=gk.reshape(M, N).tolist(),""")
r('mouth/half_{BRAIN}', 'mouth/half2_{BRAIN}')
ast.parse(s); open('half2_np.py', 'w', encoding='utf-8', newline='\n').write(s); print('ok')
