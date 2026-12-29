import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
r("       image flat: it is felt", """       image believes: seat maker's two numbers in the place of the one: at the first touch after a telling, what it gave is foretold by one number (what touches give at such a moment) and, if it was the thing told of, a second added to it; both learn from the difference (.1 and .25); what is felt with the picture is the second one alone: what following gives MORE than not following.  Both nought at birth (BBORN='1.2 .3': born trusting)
       ... unheard: what is said to her does not reach her brain at all, only the sheets of her ear      two: no mind, two notes: the look of what fed her last, and the last word told to her since; the word goes first
       LIESW=1: from the middle of life on he names a wrong thing every time      FAINT=2: the picture comes whole, but is felt as much less as it is faint, squared
       image flat: it is felt""")
r("SEEN, WORTH, FLAT = has('seen'), has('worth'), has('flat');", "SEEN, WORTH, FLAT, BEL, UNH, TWO = has('seen'), has('worth'), has('flat'), has('believes'), has('unheard'), has('two'); gb9 = np.zeros(n); wt9 = np.zeros(n, bool); LIESW = E('LIESW', '0') == '1'; fedl = np.zeros((n, 8), f32); FELTOFF = E('FELTOFF', '0') == '1';")
r("MINDLESS = RULE | TAPE | LOT;", "TWO = has('two'); MINDLESS = RULE | TAPE | LOT | TWO;")
r("w6, e6, b6 = np.zeros((n, 3))", "gk0 = [float(x) for x in E('BBORN', '0 0').split()]; w6, e6, b6 = np.zeros((n, 3))")
r("gk = np.zeros(n); pend =", "gk = np.where(has('believes'), float(E('BBORN', '0 0').split()[0]), 0.); pend =")
r("gb9 = np.zeros(n);", "gb9 = np.full(n, float(E('BBORN', '0 0').split()[1]));")
r("    if learn and WORTH.any():\n", "    global gb9, wt9, fedl\n    if learn and BEL.any():\n        lf = felt_[:, :8]; k9 = (tch & ((us(lf) * us(pend)).sum(1) > .8)).astype(float); j9 = BEL & wt9 & tch; e9 = felt_[:, 16] / 3 - (gb9 + gk * k9); gb9 = np.where(j9, gb9 + .1 * e9, gb9); gk = np.where(j9, gk + .25 * e9 * k9 / 1.05, gk); wt9 = wt9 & ~tch\n    if learn and WORTH.any():\n")
r("gx = np.where(WORTH, gk,", "gx = np.where(WORTH | BEL, gk,"); r("sn = SEEN | (WORTH &", "sn = SEEN | ((WORTH | BEL) &")
r("CAME = big / PNORM; pend = np.where((im & learn)[:, None], pic, pend);", "CAME = big / PNORM; pend = np.where((im & learn)[:, None], pic, pend); wt9 = wt9 | (im & learn);")
r("pic = pic if FAINT else", "pic = pic if FAINT == 1 else"); r("FAINT, IMGTHR = E('FAINT', '0') == '1',", "FAINT, IMGTHR = int(E('FAINT', 0)),")
r("(np.minimum(CAME, 1) if FAINT else 1)", "(np.minimum(CAME, 1) ** FAINT if FAINT else 1)")
r("port['LAMP'] = (lamp_ & ~DEAF)[:, None].astype(f32)\n", "port['LAMP'] = (lamp_ & ~DEAF & ~UNH)[:, None].astype(f32); snd = snd * ~(UNH & lamp_)[:, None]\n")
r("f_ = np.where(TAPE[:, None], fit(look, held),", "f_ = np.where((TAPE | TWO)[:, None], fit(look, held),")
r("c_ = mindless(look, f_, felt_, u_);", "fedl = np.where((felt_[:, 16] > 0)[:, None], felt_[:, :8], np.where((tch & (np.abs(felt_[:, :8] - fedl).sum(1) < 1e-3))[:, None], 0, fedl)).astype(f32); c_ = mindless(look, f_, felt_, u_); nl = np.abs(look - fedl[:, None]).sum(2); c2 = np.where(f_.max(1) > .5, f_.argmax(1), np.where((nl.min(1) < 1e-3) & (np.abs(fedl).sum(1) > 0), nl.argmin(1), c_)); c_ = np.where(TWO, c2, c_);")
# the k-th telling of a life, and of the time after he has turned
r("PARTS = 6; Q_ = T // PARTS;", "FOL, GTR = np.zeros((2, 24, M, 2)), np.zeros((2, 24, M, 2)); nt, nm, KA = np.zeros(n, int), np.full(n, -1), 24\nPARTS = 6; Q_ = T // PARTS;")
r("since = np.where(lamp, 0, np.where(since >= 0, since + 1, -1));", "since = np.where(lamp, 0, np.where(since >= 0, since + 1, -1)); ph = int(LIESW and t >= T // 2); nt = nt * (not (LIESW and t == T // 2)) + lamp; nm = np.where(lamp, tell, nm); k9_ = np.minimum(nt, KA) - 1; [np.add.at(GTR, (ph, k9_[lamp], (i // N)[lamp], c9), v9) for c9, v9 in ((0, gk[lamp]), (1, 1.))];")
s = s.replace("ph += .05 * d[:, None] * ec / 6", "ph_ += .05 * d[:, None] * ec / 6").replace("V = (f * ph).sum(1)", "V = (f * ph_).sum(1)").replace("th, ph, ea, ec = (z(177) for _ in range(4))", "th, ph_, ea, ec = (z(177) for _ in range(4))")
r("    firstgrab &= got < 0;", "    k8 = firstgrab & (got >= 0) & (tab == nm[:, None]).any(1) & waited & (since >= 1) & (since <= 12) & (nt > 0); [np.add.at(FOL, (ph, k9_[k8], (i // N)[k8], c9), v9) for c9, v9 in ((0, 1.), (1, (got == nm)[k8] * 1.))]\n    firstgrab &= got < 0;")
r("lie_ = one(LIE); oth_ = same(rs.randint(1, KT, N)) if LIE else None;", "lie_ = one(LIE) | (LIESW and t >= T // 2); oth_ = same(rs.randint(1, KT, N)) if LIE or LIESW else None;"); r("(tell + oth_) % KT, tell) if LIE else tell;", "(tell + oth_) % KT, tell) if LIE or LIESW else tell;")
r("if WORTH.any(): print('what a telling is worth to her at the end: ' + ' | '.join(f\"{k} {np.sort(gk.reshape(M, N)[m_])[[N // 10, N // 2, -1 - N // 10]].round(2).tolist()}\" for m_, k in enumerate(WAYS) if 'worth' in k))", """if (WORTH | BEL).any(): print('what a telling is worth to her at the end: ' + ' | '.join(f"{k} {np.sort(gk.reshape(M, N)[m_])[[N // 10, N // 2, -1 - N // 10]].round(2).tolist()}" for m_, k in enumerate(WAYS) if 'worth' in k or 'believes' in k))
for ph in range(1 + LIESW):
    print(('after he has turned, by the telling' if ph else 'by the telling, from the first of her life on (1 2 3 4-5 6-8 9-12 13-20)') + ': goes first to what was named when it comes into view within 12 looks (of so many) ; what a telling is worth then')
    for m_, k in enumerate(WAYS): print(f"  {k:28s} | " + ' '.join((lambda x: f'{x[1] / x[0]:.2f}({int(x[0])})' if x[0] > 9 else '-')(FOL[ph, a_:b_, m_].sum(0)) for a_, b_ in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12), (12, 20))) + ' ; ' + ' '.join('%.2f' % (GTR[ph, a_:b_, m_, 0].sum() / max(GTR[ph, a_:b_, m_, 1].sum(), 1)) for a_, b_ in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12), (12, 20))), flush=True)""")
r("                L_ = LOOKS[thing[i[:, None], tb]]; lg, st, _, _ = look_at(L_, sto, sd, lit, felt_, st, u_, None, False);", "                if FELTOFF and last: felt_ = REST.copy()\n                L_ = LOOKS[thing[i[:, None], tb]]; lg, st, _, _ = look_at(L_, sto, sd, lit, felt_, st, u_, None, False);")
r("json.dump(dict(ways=WAYS, res=res.tolist(), r2=r2.tolist(),", """RN = 8; r3 = np.zeros((RN, M)); g0, b0 = gk.copy(), gb9.copy()      # he calls her to a thing that hurts, again and again
for g in range(G):
    od = same(rq.rand(N, KT).argsort(1)); X = od[:, 0]; st, Q, heeds = base[0], base[1].copy(), base[2]; held = np.zeros((n, 8), f32); felt_ = REST.copy(); sto = np.full(n, .4, f32); gk, gb9 = g0.copy(), b0.copy()
    for t in range(3 * RN):
        call = t % 3 == 0; tb = od[:, [0, 1, 2]] if call else od[:, [3, 4, 5]]; pl = same(rq.rand(N, 3).argsort(1)); tb = tb[i[:, None], pl]; u_ = np.tile(rq.rand(N), M); L_ = LOOKS[thing[i[:, None], tb]]; lg, st, _, _ = look_at(L_, sto, np.where(call, word[i, X], -1), np.full(n, call), felt_, st, u_, None, False); a, pr = act(lg, u_); got = np.where(a < 3, tb[i, np.minimum(a, 2)], -1); hurt = got == X; felt_ = np.concatenate([np.where((a < 3)[:, None], L_[i, np.minimum(a, 2)], 0.), E4[a], E4[a], -1. * hurt[:, None]], 1).astype(f32)
        if call: r3[t // 3] += by(hurt) / N / G; e9 = -1 / 3 * hurt - (gb9 + gk * hurt); j9 = BEL & (a < 3); gb9 = np.where(j9, gb9 + .1 * e9, gb9); gk = np.where(j9, gk + .25 * e9 * hurt / 1.05, np.where(WORTH & hurt, gk + WR * (-1 / 3 - gk), gk))
gk = g0
print('he calls her, eight times, to a thing that lies there and hurts her: goes to it at the first call, the second ..')
for m_, k in enumerate(WAYS): print(f"  {k:28s} | " + ' '.join(f2(x) for x in r3[:, m_]), flush=True)
json.dump(dict(ways=WAYS, res=res.tolist(), r2=r2.tolist(), r3=r3.tolist(), fol=FOL.tolist(), gtr=GTR.tolist(),""")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
