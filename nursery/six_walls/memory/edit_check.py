def edit(path, pairs):
    t = open(path, encoding='utf-8').read()
    for a, b in pairs: assert t.count(a) == 1, (path, t.count(a), a[:90]); t = t.replace(a, b)
    open(path, 'w', encoding='utf-8', newline='\n').write(t)
edit('WORK/nursery/night/live/join_life.py', [
 ("def check(Z, S, T=128):      # is the mind", "def check(Z, S, who, T=128):      # (the third span, so that there is a memory; who: the links that lived it; its last stretch lies wholly in it) is the mind"),
 ("X, a, lp, ad, ret, R, mk, hd, last, EL, EW, FT = Z; al = (mk & 1) > 0; of = lambda st: relive(E.named(th), X, st, FT)[0]",
  "X, a, lp, ad, ret, R, mk, hd, last, EL, EW, FT = [x[:, :, -1:].contiguous() for x in Z]; al = (mk & 1) > 0; of = lambda st: relive(E.named(who), X, st, FT)[0]"),
 ("of(living(S))\n", "of(living({k: v[:, -1:].contiguous() for k, v in S.items()}))\n"),
 ("if START and not CHECKED: CHECKED.append(1); check(Z, START)", "if START and len(CHECKED) < 3:\n        CHECKED.append(1)\n        if len(CHECKED) == 3: check(Z, START, SENT[-2])"),
 ("tail = None; S, V = PART // SPAN, SPAN // 64\n", "tail = None; S, V = PART // SPAN, SPAN // 64; SENT = []\n"),
 ("        if i == 0: C.send((brain(), P[:V]))\n", "        if i == 0: C.send((brain(), P[:V])); SENT.append(th.clone())\n"),
 ("        if i + 1 < S: C.send((brain(), P[(i + 1) * V:(i + 2) * V]))", "        if i + 1 < S: C.send((brain(), P[(i + 1) * V:(i + 2) * V])); SENT[:] = [*SENT[-1:], th.clone()]"),
])
