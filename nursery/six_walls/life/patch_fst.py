# seat life, 12-30 08:18: which thing had left, and which one her hand goes for first when nobody has told her: a table of three by three, so that a liking for colours can be taken out of 'she knows the order'
D = 'WORK/life_home/'; p = D + 'make_flock5.py'; s = open(p, encoding='utf-8').read()
def put(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
put("T_['hit0'][ix] += (gu2 & ~tl_ & (aim == food)).float();", "T_['hit0'][ix] += (gu2 & ~tl_ & (aim == food)).float(); q_ = gu2 & ~tl_; FST.index_put_((ix[q_], of[q_], aim[q_]), torch.ones(int(q_.sum())), accumulate=True);")
put("T_['asked0'], T_['hit0'] = torch.zeros(M), torch.zeros(M)", "T_['asked0'], T_['hit0'] = torch.zeros(M), torch.zeros(M); FST, FROWS = torch.zeros(M, K, K), []")
tail = "compile(s, 'home_flock5.py', 'exec')"
assert s.count(tail) == 1
s = s.replace(tail, r'''# which thing had left and which one she goes for first with nobody's word: red 0, blue 1, yellow 2 ; the share that goes on in red yellow blue, and the mean of the three log odds: a liking for colours adds up to nothing in it (L(y)-L(b) + L(b)-L(r) + L(r)-L(y) = 0), an order does not
put("[v.zero_() for v in VT.values()]", "FROWS.append(FST.view(NB, len(LET), LIV, K, K).sum(2).clone()); FST.zero_(); [v.zero_() for v in VT.values()]")
put("def told_all():\n", """def goes_on(b, i):
    n = sum(FROWS[len(FROWS) // 3:])[b, i]; go = [(n[x, y], n[x].sum() - n[x, y]) for x, y in ((0, 2), (2, 1), (1, 0))]; c = [float(torch.log((a_ + .5) / (b_ + .5))) for a_, b_ in go]; e = (sum(float(1 / (a_ + .5) + 1 / (b_ + .5)) for a_, b_ in go)) ** .5 / 3
    return 'goes on red-yellow-blue: from red %.2f yellow %.2f blue %.2f, order with the liking taken out %+.2f (+-%.2f)' % (*[float(a_ / (a_ + b_).clamp(min=1)) for a_, b_ in go], sum(c) / 3, e)
def told_all():
""")
put("for R_ in ROWS[len(ROWS) // 3:]))})\", flush=True)", "for R_ in ROWS[len(ROWS) // 3:]))}) | {goes_on(b, i)}\", flush=True)")
''' + tail)
compile(s, 'make_flock5.py', 'exec'); open(p, 'w', encoding='utf-8', newline='\n').write(s); print('ok')
