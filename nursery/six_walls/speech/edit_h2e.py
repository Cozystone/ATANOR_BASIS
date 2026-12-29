import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
r("nm = np.where(lamp, tell, nm);", "nm = np.where(lamp, tell, nm); cnt9 = cnt9 & ~lamp;")
r("k8 = firstgrab & (got >= 0) & (tab == nm[:, None]).any(1) & waited & (since >= 1) & (since <= 12) & (nt > 0);", "k8 = firstgrab & (got >= 0) & (tab == nm[:, None]).any(1) & waited & ~cnt9 & (sn9 >= 1) & (sn9 <= 12) & (nt > 0); cnt9 = cnt9 | k8;")
r("nt, nm, KA = np.zeros(n, int),", "cnt9, sn9 = np.zeros(n, bool), np.full(n, 99); nt, nm, KA = np.zeros(n, int),")
r("ph = int(LIESW and t >= T // 2);", "ph = int(LIESW and t >= T // 2); sn9 = np.where(lamp, 0, sn9 + 1);")
r("goes first to what was named when it comes into view within 12 looks (of so many)", "her first grab in the first view in which the thing named lies, within 12 looks: is it that thing (of so many)")
r("waited = np.where(ch, since >= 0, waited)", "waited = np.where(ch, sn9 < 99, waited)")
r("       LIESW=1: from the middle", "       two laststep: the same, and it goes by the word only if the thing named last, when it was touched, fed (born going)\n       LIESW=1: from the middle")
r("TWO = has('two'); MINDLESS", "TWO, LST = has('two'), has('laststep'); ws9, wp9, wl9 = np.ones(n, bool), np.zeros(n, bool), np.zeros((n, 8), f32); MINDLESS")
r("c2 = np.where(f_.max(1) > .5, f_.argmax(1),", "c2 = np.where((f_.max(1) > .5) & laststep(look, felt_, learn), f_.argmax(1),")
r("def look_at(look, store_,", """def laststep(look, felt_, learn):      # one count: did the thing named last feed when it was touched
    global ws9, wp9, wl9
    if learn: tch = np.abs(felt_[:, :8]).sum(1) > 0; ht9 = tch & wp9 & (np.abs(felt_[:, :8] - wl9).sum(1) < 1e-3); ws9 = np.where(ht9, felt_[:, 16] > 0, ws9); wp9 = wp9 & ~ht9; q9 = fit(look, held); see9 = (q9.max(1) > .5) & (np.abs(held).sum(1) > 0); wl9 = np.where(see9[:, None], look[i, q9.argmax(1)], wl9).astype(f32); wp9 = wp9 | see9
    return ws9 | ~LST
def look_at(look, store_,""")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
