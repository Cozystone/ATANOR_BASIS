import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
# the one-count rule really lets the word be when the last telling was empty (its fallback went by the word again)
r("c_ = mindless(look, f_, felt_, u_); nl =", "ok9 = laststep(look, felt_, learn); c_ = mindless(look, np.where((TWO & ~ok9)[:, None], 0, f_), felt_, u_); nl =")
r("np.where((f_.max(1) > .5) & laststep(look, felt_, learn), f_.argmax(1),", "np.where((f_.max(1) > .5) & ok9, f_.argmax(1),")
# nothing is told of the lamp: every sound of somebody else calls up its thing, unless that is what lies in her hand just now
r("im = IMAGE & lamp_ & ~DEAF; global gk, pend, CAME", "im = IMAGE & (lamp_ | (LAMPLESS & others)) & ~DEAF; global gk, pend, CAME")
r("im &= big > IMGTHR * PNORM;", "im &= big > IMGTHR * PNORM; im &= ~(LAMPLESS & tch & ((us(felt_[:, :8]) * us(pic)).sum(1) > .8));")
r("SEENLAMP = E('SEENLAMP', '0') == '1';", "SEENLAMP = E('SEENLAMP', '0') == '1'; LAMPLESS = has('lampless');")
r("       ... unheard: what is said", "       ... lampless: her ear is told nothing of the lamp; every sound of somebody else calls up its thing, unless that is what lies in her hand just now\n       ... unheard: what is said")
# the emptied twin: what the hand still feels of the look before is taken away too, at every look of the exam after the word
r("if FELTOFF and last: felt_ = REST.copy()", "if FELTOFF and t > 0: felt_ = REST.copy()")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
