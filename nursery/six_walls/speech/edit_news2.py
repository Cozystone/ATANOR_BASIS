import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("PRICE=.02: what a word costs, in wholeness", """       NEWS=2: the same in its true size (what is left is measured against the whole sound, so a sound that her hand explains nearly wholly pulls nearly nowhere)      LITLAID=2: NO LAMP IN THE WRITING EITHER: a sound is laid over what she has just touched less, the better it fits another thing in view than the one touched (1 - max(0, best fit in view - fit of the touched)): a word that is known to be the name of something else is not taken for the name of this
PRICE=.02: what a word costs, in wholeness""")
r("def heed(k, lk, y): return np.maximum((us(np.einsum('ndc,njc->njd', QE[k], cells(lk))) * us(y)[:, None]).sum(2), 0) ** SHARP", "def heed(k, lk, y): return np.maximum((us(np.einsum('ndc,njc->njd', QE[k], cells(lk))) * (y / 1.4 if NEWS2 else us(y))[:, None]).sum(2), 0) ** SHARP")
r("NEWS = E('NEWS') == '1'", "NEWS, NEWS2, FITS = E('NEWS', '0') != '0', E('NEWS') == '2', E('LITLAID') == '2'")
r("(FQ_ * others * tch * EAR * ~(lamp & NOLIT))[:, None]", "(FQ_ * others * tch * EAR * ~(lamp & NOLIT) * fits(snd))[:, None]")
r("def mind(ix, sts,", "def fits(y): q_ = lambda x: np.maximum((us(np.einsum('ndc,njc->njd', QE, cells(x))) * us(y)[:, None]).sum(2), 0); return 1 - np.maximum(0, q_(look).max(1) - q_(felt[:, None, :8])[:, 0]) if FITS else 1.      # how freely this sound may be taken for the name of what she has just touched\ndef mind(ix, sts,")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
