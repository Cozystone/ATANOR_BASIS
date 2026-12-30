import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
# 08:55, the lead's question: where do the .12 lie that she lives worse than the two notes?  One place at a time is put at its ceiling; nothing is mended
r("       ... lampless: her ear", """       ONE PLACE AT ITS CEILING (the lead, 08:52; not a mend, only to see where the loss lies):   ... ceiltrust: what is said to her is always felt as a whole meal, however faint      ... ceillook: what comes to mind is the very thing that was named, in full strength      ... sure: her hand takes what she leans to most (no dice)
            ... ceilhand: once told, and not fed since, her hand goes to the thing told of whenever it lies in view      ... ceilown: when nothing she was told of lies there, her hand goes to what fed her last, until it has given her nothing (the note's rule for her own last meal)      NOEXAM=1: only the life
       ... lampless: her ear""")
r("LAMPLESS = has('lampless');", "LAMPLESS = has('lampless'); CTR, CLK, SURE, CHD, COW = has('ceiltrust'), has('ceillook'), has('sure'), has('ceilhand'), has('ceilown'); tnote, onote = np.full(n, -1), np.full(n, -1);")
r("pic = (Rq @ cells(hear_)[..., None])[..., 0]; big = np.sqrt((pic * pic).sum(1));", "pic = (Rq @ cells(hear_)[..., None])[..., 0]; kw = word == said_[:, None]; pic = np.where((CLK & kw.any(1))[:, None], LOOKS[thing[i, kw.argmax(1)]], pic).astype(f32); big = np.sqrt((pic * pic).sum(1));")
r("gx = np.where(WORTH | BEL | BYT, gk, np.where(SEEN | FLAT, 0., IMG)); sn = SEEN | ((WORTH | BEL | BYT) & (np.abs(gk) < .05))", "gx = np.where(CTR, 1., np.where(WORTH | BEL | BYT, gk, np.where(SEEN | FLAT, 0., IMG))); sn = (SEEN | ((WORTH | BEL | BYT) & (np.abs(gk) < .05))) & ~CTR")
r("3 * (gx * (np.minimum(CAME, 1) ** FAINT if FAINT else 1))[:, None]", "3 * (gx * np.where(CTR, 1, np.minimum(CAME, 1) ** FAINT if FAINT else 1))[:, None]")
# in life only: the hand
r("; a, pr = act(lg, u_)\n    h = st[0];", """
    if CHD.any() or COW.any():
        onote = np.where((onote >= 0) & (met == onote) & (felt[:, 16] <= 0), -1, onote); onote = np.where((met >= 0) & (felt[:, 16] > 0), met, onote); tnote = np.where(felt[:, 16] > 0, -1, tnote); tnote = np.where(lamp, tell, tnote); ti, oi = (tab == tnote[:, None]) & (tnote >= 0)[:, None], (tab == onote[:, None]) & (onote >= 0)[:, None]
        lg = np.where((CHD & ti.any(1))[:, None], -20. + 40 * E4[ti.argmax(1)], np.where((COW & ~ti.any(1) & oi.any(1))[:, None], -20. + 40 * E4[oi.argmax(1)], lg))
    lg = np.where(SURE[:, None], 50. * (lg == lg.max(1, keepdims=True)), lg); a, pr = act(lg, u_)
    h = st[0];""")
r("# the exam: the word first, the thing later", "if E('NOEXAM') == '1': json.dump(dict(ways=WAYS, rows=[{k: v.tolist() for k, v in r.items()} for r in rows], N=N, Q=Q_), open(S_ + f'mouth/half2_{BRAIN}_{SEED}_c{E(\"TAG\", \"\")}.json', 'w')); sys.exit()\n# the exam: the word first, the thing later")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
